from dataclasses import replace

import numpy as np
import pytest

from rankers.base import MarketState, Swipes
from rankers.mf import LikeModel, MFRanker, OneSidedMFRanker, ShuffledMFRanker
from sim.config import Config
from sim.market import simulate
from sim.preferences import build_world
from sim.runner import RANKERS

CFG = Config(n_a=180, n_b=120, days=6)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def model(shape, **settings) -> LikeModel:
    return LikeModel(shape, rng=np.random.default_rng(0), **settings)


def fake_likes(shape=(300, 200), taste=1.0, seen_share=0.4, seed=0):
    """(true logits, seen, liked) for people with 2 real taste dimensions."""
    rng = np.random.default_rng(seed)
    n, m = shape
    truth = -1 + rng.normal(0, 0.7, (n, 1)) + rng.normal(0, 1, (1, m))
    truth = truth + taste * rng.normal(size=(n, 2)) @ rng.normal(size=(2, m))
    seen = rng.random(shape) < seen_share
    return truth, seen, seen & (rng.random(shape) < sigmoid(truth))


def test_learns_taste_for_people_never_seen():
    truth, seen, liked = fake_likes()
    full, averages_only = model(truth.shape, dims=2), model(truth.shape, dims=0)
    for m in (full, averages_only):
        m.fit(seen, liked, sweeps=40)
    corr = [np.corrcoef(m.logits()[~seen], truth[~seen])[0, 1] for m in (full, averages_only)]
    assert corr[0] > 0.85
    assert corr[0] > corr[1] + 0.1


def test_chances_are_honest_with_firm_penalties():
    """The market's settings are lighter. They make more matches but overshoot on data like this."""
    truth, seen, liked = fake_likes()
    m = model(truth.shape, dims=2, average_penalty=1, taste_penalty=4)
    m.fit(seen, liked, sweeps=40)
    guess, real = sigmoid(m.logits()[~seen]), sigmoid(truth[~seen])
    for low, high in ((0, 0.2), (0.2, 0.5), (0.5, 1)):
        group = (guess >= low) & (guess < high)
        assert guess[group].mean() == pytest.approx(real[group].mean(), abs=0.05)


def test_every_sweep_improves_the_fit():
    _, seen, liked = fake_likes()
    m = model(seen.shape, dims=3)

    def loss():
        x = m.logits()
        fit = np.logaddexp(0, np.where(liked, -x, x))[seen].sum()
        penalty = m.average_penalty * ((m.rows[:, 0] ** 2).sum() + (m.cols[:, 0] ** 2).sum())
        penalty += m.taste_penalty * ((m.rows[:, 1:] ** 2).sum() + (m.cols[:, 1:] ** 2).sum())
        return fit + penalty / 2

    losses = []
    for _ in range(12):
        m.fit(seen, liked, sweeps=1)
        losses.append(loss())
    assert (np.diff(losses) <= 1e-6).all()


def test_with_no_swipes_everyone_looks_the_same():
    m = model((5, 4))
    m.fit(np.zeros((5, 4), bool), np.zeros((5, 4), bool), sweeps=3)
    assert np.ptp(m.logits()) == pytest.approx(0, abs=1e-9)
    assert np.isfinite(m.logits()).all()


def test_a_newcomer_is_treated_as_average():
    truth, seen, liked = fake_likes()
    seen[:, 0] = liked[:, 0] = False  # nobody has seen person 0 yet
    m = model(truth.shape, dims=2)
    m.fit(seen, liked, sweeps=40)
    popularity = m.logits().mean(axis=0)
    assert np.quantile(popularity, 0.2) < popularity[0] < np.quantile(popularity, 0.8)


@pytest.fixture(scope="module")
def world():
    return build_world(CFG, seed=0)


def ready(world) -> MFRanker:
    ranker = MFRanker()
    ranker.reset(world, np.random.default_rng(0))
    return ranker


def swipes(*rows) -> Swipes:
    side, swiper, target, liked = np.array(rows).T
    return Swipes(side, swiper, target, liked.astype(bool))


def test_observe_keeps_likes_and_passes_for_the_right_direction(world):
    mf = ready(world)
    mf.observe(swipes((0, 3, 7, 1), (0, 3, 8, 0), (1, 7, 3, 1)))
    assert mf.seen["a"].sum() == 2 and mf.seen["b"].sum() == 1
    assert mf.liked["a"][3, 7] and not mf.liked["a"][3, 8]
    assert mf.liked["b"][7, 3]


def test_a_later_answer_replaces_the_first(world):
    """Someone you passed on can like you, and then you may like them back."""
    mf = ready(world)
    mf.observe(swipes((0, 3, 7, 0)))
    mf.observe(swipes((0, 3, 7, 1)))
    assert mf.liked["a"][3, 7]


def test_score_is_the_chance_of_liking_each_other(world):
    mf = ready(world)
    rng = np.random.default_rng(1)
    rows = [
        (
            side,
            rng.integers(world.n("ab"[side])),
            rng.integers(world.n("ba"[side])),
            rng.random() < 0.4,
        )
        for side in rng.integers(0, 2, 3000)
    ]
    mf.observe(swipes(*rows))
    state = MarketState(world, day=1, likes_received={})
    a, b = mf.scores("a", state), mf.scores("b", state)
    assert a.shape == (CFG.n_a, CFG.n_b)
    np.testing.assert_allclose(a, b.T, atol=1e-6)
    np.testing.assert_allclose(a, mf.chances("a") * mf.chances("b").T, atol=1e-6)


def test_never_reads_the_answers(world):
    """Only swipes: hiding the true preferences and the hidden traits changes nothing."""
    blind = replace(
        world, **dict.fromkeys(("P", "Q", "P_back", "Q_back", "DA", "DB")), a=None, b=None
    )
    blind = replace(blind, DA_back=None, DB_back=None)
    object.__setattr__(blind, "n", world.n)
    mf = ready(blind)
    mf.observe(swipes((0, 3, 7, 1), (1, 7, 3, 1)))
    assert np.isfinite(mf.scores("a", MarketState(blind, day=1, likes_received={}))).all()


def test_first_day_lists_differ_between_viewers(world):
    mf = ready(world)
    everyone = np.ones((CFG.n_a, CFG.n_b), bool)
    lists = mf.lists("a", MarketState(world, day=0, likes_received={}), everyone, 10)
    assert len({tuple(row) for row in lists}) > CFG.n_a // 2


def test_one_sided_version_ignores_whether_they_like_you_back(world):
    mf = OneSidedMFRanker()
    mf.reset(world, np.random.default_rng(0))
    mf.observe(swipes((0, 3, 7, 1), (0, 3, 8, 0), (1, 7, 3, 1)))
    state = MarketState(world, day=1, likes_received={})
    np.testing.assert_allclose(mf.scores("a", state), mf.chances("a"), atol=1e-6)


def test_shuffled_version_keeps_popularity_and_gives_people_someone_elses_taste(world):
    rng = np.random.default_rng(1)
    rows = [
        (0, rng.integers(CFG.n_a), rng.integers(CFG.n_b), rng.random() < 0.4) for _ in range(4000)
    ]
    real, shuffled = MFRanker(), ShuffledMFRanker()
    for ranker in (real, shuffled):
        ranker.reset(world, np.random.default_rng(0))
        ranker.observe(swipes(*rows))
    m = real.models["a"]
    taste = m.rows[:, 1:] @ m.cols[:, 1:].T
    logit = np.log(shuffled.chances("a") / (1 - shuffled.chances("a")))
    swapped = logit - m.base - m.rows[:, :1] - m.cols[:, 0]
    order = [np.abs(taste - row).sum(axis=1).argmin() for row in swapped]
    assert sorted(order) == list(range(CFG.n_a))  # everyone's taste is used exactly once
    assert np.mean(np.array(order) == np.arange(CFG.n_a)) < 0.05  # almost nobody has their own


def test_popularity_variety_and_taste_each_add_matches():
    def matches(name, **settings):
        world = build_world(replace(Config(), **settings), seed=0)
        return simulate(world, RANKERS[name]()).matched.sum()

    popularity_only = matches("mf", mf_dims=0)
    shuffled = matches("mf_shuffled")
    assert matches("random") * 1.1 < popularity_only
    assert popularity_only * 1.1 < shuffled
    assert shuffled * 1.03 < matches("mf")

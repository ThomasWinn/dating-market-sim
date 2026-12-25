from dataclasses import replace

import numpy as np
import pytest

from rankers.base import MarketState, Swipes
from rankers.two_tower import (
    Ratings,
    ShuffledProfilesTwoTower,
    TwoTowerModel,
    TwoTowerRanker,
)
from sim.config import Config
from sim.market import simulate
from sim.preferences import OTHER, SIDES, build_world
from sim.runner import RANKERS

CFG = Config(n_a=180, n_b=120, days=6)
SIZES = {"a": 180, "b": 120}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fake_market(hidden=0.0, visible=0.0, back_shift=0.0, seen_share=0.4, answered=1.0, seed=0):
    """Profiles, true logits of liking, and what the app logged. `hidden` is taste no profile shows;
    `visible` is taste for people with the same first two traits."""
    rng = np.random.default_rng(seed)
    traits = {s: rng.random((n, 3)) for s, n in SIZES.items()}
    truth, ratings = {}, {}
    for s in SIDES:
        n, m = SIZES[s], SIZES[OTHER[s]]
        z, other = ((traits[x][:, :2] - 0.5) * 3.5 for x in (s, OTHER[s]))
        truth[s] = -0.5 + rng.normal(0, 0.5, (n, 1)) + rng.normal(0, 0.5, (1, m))
        truth[s] += hidden * rng.normal(size=(n, 2)) @ rng.normal(size=(2, m))
        truth[s] += visible * z @ other.T
    for s in SIDES:
        shape = truth[s].shape
        seen = rng.random(shape) < seen_share
        liked = seen & (rng.random(shape) < sigmoid(truth[s]))
        back = rng.random(shape) < sigmoid(truth[OTHER[s]].T + back_shift)
        done = liked & (rng.random(shape) < answered)
        ratings[s] = Ratings(seen, liked, done, done & back)
    return traits, truth, ratings


def fitted(traits, ratings, steps=400, **settings) -> TwoTowerModel:
    model = TwoTowerModel(traits, np.random.default_rng(0), Config(), **settings)
    model.fit(ratings, steps)
    return model


def corr(x, y):
    return np.corrcoef(x.ravel(), y.ravel())[0, 1]


def hide(ratings, s, people):
    """Remove everything these people did, and everything done to them."""
    for table in vars(ratings[s]).values():
        table[people] = False
    for table in vars(ratings[OTHER[s]]).values():
        table[:, people] = False


def test_learns_hidden_taste_for_pairs_never_seen():
    traits, truth, ratings = fake_market(hidden=1.2)
    full, no_ids = (fitted(traits, ratings, use_ids=u) for u in (True, False))
    for s in SIDES:
        new = ~ratings[s].seen
        assert corr(full.like_logits(s)[new], truth[s][new]) > 0.7
        assert corr(no_ids.like_logits(s)[new], truth[s][new]) < 0.4


def test_scores_newcomers_from_their_profiles():
    traits, truth, ratings = fake_market(visible=1.0)
    newcomers = np.arange(20)
    hide(ratings, "b", newcomers)
    full, no_traits = (fitted(traits, ratings, use_traits=u) for u in (True, False))
    guess, real = full.like_logits("a")[:, newcomers], truth["a"][:, newcomers]
    assert corr(guess, real) > 0.6
    assert corr(full.like_logits("b")[newcomers], truth["b"][newcomers]) > 0.6
    # With IDs alone, nobody can tell one newcomer from another.
    assert np.ptp(no_traits.like_logits("a")[:, newcomers], axis=1) == pytest.approx(0, abs=1e-5)


def test_liking_back_is_learned_separately_from_liking():
    traits, _, ratings = fake_market(hidden=0.5, back_shift=-1.5)
    model = fitted(traits, ratings)
    for s in SIDES:
        liked = ratings[s].liked
        guess = sigmoid(model.back_logits(OTHER[s])).T[liked].mean()
        assert guess == pytest.approx(ratings[s].matched[liked].mean(), abs=0.06)
        assert guess < sigmoid(model.like_logits(OTHER[s])).T[liked].mean() - 0.1


def test_unanswered_likes_are_not_counted_as_rejections():
    traits, _, ratings = fake_market(answered=0.3)
    model = fitted(traits, ratings)
    for s in SIDES:
        answered = ratings[s].answered
        guess = sigmoid(model.back_logits(OTHER[s])).T[answered].mean()
        assert guess == pytest.approx(ratings[s].matched[answered].mean(), abs=0.08)


def test_before_any_swipes_everyone_looks_the_same():
    traits, _, ratings = fake_market(seen_share=0)
    model = fitted(traits, ratings, steps=5)
    assert np.ptp(model.like_logits("a")) == pytest.approx(0, abs=1e-6)


def test_same_seed_same_model():
    traits, _, ratings = fake_market(hidden=1)
    one, two = (fitted(traits, ratings, steps=20).like_logits("a") for _ in range(2))
    np.testing.assert_array_equal(one, two)


@pytest.fixture(scope="module")
def world():
    return build_world(CFG, seed=0)


def ready(world, kind=TwoTowerRanker):
    ranker = kind()
    ranker.reset(world, np.random.default_rng(0))
    return ranker


def swipes(*rows) -> Swipes:
    """Rows of (side, swiper, target, liked, answering)."""
    side, swiper, target, liked, answering = np.array(rows).T
    return Swipes(side, swiper, target, liked.astype(bool), answering.astype(bool))


def test_an_answer_is_recorded_on_the_like_it_answers(world):
    ranker = ready(world)
    ranker.observe(swipes((0, 3, 7, 1, 0), (0, 4, 7, 1, 0), (0, 5, 7, 0, 0)))
    ranker.observe(swipes((1, 7, 3, 1, 1), (1, 7, 4, 0, 1)))
    men, women = ranker.ratings["a"], ranker.ratings["b"]
    assert men.seen.sum() == 3 and men.liked.sum() == 2
    assert men.answered[3, 7] and men.matched[3, 7]
    assert men.answered[4, 7] and not men.matched[4, 7]
    assert not women.seen.any()  # answering isn't browsing


def test_score_is_the_chance_you_like_them_and_they_like_you_back(world):
    ranker = ready(world)
    rng = np.random.default_rng(1)
    pairs = [(side, rng.integers(120), rng.integers(120)) for side in (0, 1) for _ in range(900)]
    ranker.observe(swipes(*((*p, rng.random() < 0.4, 0) for p in pairs)))
    state = MarketState(world, day=1, likes_received={})
    for s in SIDES:
        like, back = ranker.chances(s)
        np.testing.assert_allclose(like, sigmoid(ranker.model.like_logits(s)), atol=1e-6)
        np.testing.assert_allclose(back, sigmoid(ranker.model.back_logits(OTHER[s])).T, atol=1e-6)
        np.testing.assert_allclose(ranker.scores(s, state), like * back, atol=1e-6)


def test_reads_only_profiles_and_swipes(world):
    """Hide everything but what's on people's profiles: nothing changes."""

    def only_profiles(side):
        hidden = [k for k in vars(side) if k != "traits"]
        return replace(side, **dict.fromkeys(hidden))

    answers = ("P", "Q", "P_back", "Q_back", "DA", "DB", "DA_back", "DB_back")
    blind = replace(
        world, **dict.fromkeys(answers), a=only_profiles(world.a), b=only_profiles(world.b)
    )
    object.__setattr__(blind, "n", world.n)
    day = swipes((0, 3, 7, 1, 0), (1, 9, 5, 0, 0), (1, 7, 3, 1, 1))
    found = []
    for w in (world, blind):
        ranker = ready(w)
        ranker.observe(day)
        found.append(ranker.scores("a", MarketState(w, day=1, likes_received={})))
    np.testing.assert_array_equal(*found)


def test_first_day_lists_differ_between_viewers(world):
    everyone = np.ones((CFG.n_a, CFG.n_b), bool)
    state = MarketState(world, day=0, likes_received={})
    lists = ready(world).lists("a", state, everyone, 10)
    assert len({tuple(row) for row in lists}) > CFG.n_a // 2


def test_shuffled_control_gives_everyone_someone_elses_profile(world):
    real, shuffled = (
        ready(world).model.features,
        ready(world, ShuffledProfilesTwoTower).model.features,
    )
    for rows in (slice(0, CFG.n_a), slice(CFG.n_a, None)):
        one, two = real[rows].numpy(), shuffled[rows].numpy()
        assert (one == two).all(axis=1).mean() < 0.05
        np.testing.assert_allclose(np.sort(one, axis=0), np.sort(two, axis=0), atol=1e-5)


def test_learns_people_not_just_profiles_in_the_market():
    world = build_world(Config(), seed=0)
    made = [
        simulate(world, RANKERS[r]()).matched.sum()
        for r in ("random", "two_tower_traits", "two_tower")
    ]
    assert made[2] > 1.4 * max(made[:2])

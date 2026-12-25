from dataclasses import replace

import numpy as np
import pytest

from sim.config import Config, with_w
from sim.metrics import gini
from sim.population import Side
from sim.preferences import (
    build_world,
    hidden_fit,
    like_back_probs,
    like_logits,
    quantile_thresholds,
    scores,
    visible_fit,
)

N = 400
CFG = Config(n_a=N + 80, n_b=N)


def person(**values) -> Side:
    blank = {"u": 0, "w": 0, "like_rate": 0, "attention": 0, "importance": [1, 1]}
    blank |= {k: [0, 0] for k in ("traits", "ideals", "vibe", "wanted_vibe")}
    return Side(**{k: np.array([v], float) for k, v in (blank | values).items()})


def test_visible_fit_by_hand():
    viewer = person(ideals=[0.2, 0.5], importance=[1, 2])
    target = person(traits=[0.2, 0.9])
    # Exactly the age I want: 1 * (1 - 0). Off by 0.4 on something I care twice as much about.
    assert visible_fit(viewer, target)[0, 0] == pytest.approx(1 * 1 + 2 * 0.6)


def test_hidden_fit_by_hand():
    viewer, target = person(wanted_vibe=[1, -2]), person(vibe=[0.5, 1])
    assert hidden_fit(viewer, target)[0, 0] == pytest.approx(0.5 - 2)
    assert hidden_fit(target, viewer)[0, 0] == 0  # wanting someone isn't being wanted


def test_visible_share_splits_type_between_profile_and_vibe():
    world = build_world(CFG, seed=0)
    v, t, none = world.a, world.b, np.zeros(world.P.shape)
    no_vibe = replace(t, vibe=np.random.default_rng(0).normal(size=t.vibe.shape))
    no_profile = replace(t, traits=np.random.default_rng(0).random(t.traits.shape))
    only_visible, only_hidden = replace(CFG, visible_share=1.0), replace(CFG, visible_share=0.0)
    np.testing.assert_allclose(
        scores(v, t, none, only_visible), scores(v, no_vibe, none, only_visible)
    )
    np.testing.assert_allclose(
        scores(v, t, none, only_hidden), scores(v, no_profile, none, only_hidden)
    )


def test_probabilities_shape_and_range():
    world = build_world(CFG, seed=0)
    assert world.P.shape == (N + 80, N) and world.Q.shape == (N, N + 80)
    for M in (world.P, world.Q, world.P_back, world.Q_back):
        assert 0 < M.min() and M.max() < 1


def test_quantile_threshold_overshoots_low_like_rates():
    """Why thresholds are calibrated: the sigmoid leaks probability past a quantile cut."""
    world = build_world(CFG, seed=0)
    s = scores(world.b, world.a, np.zeros(world.Q.shape), CFG)
    thr = quantile_thresholds(s, world.b.like_rate)
    realized = (0.5 * (1 + np.tanh((s - thr[:, None]) / CFG.temp / 2))).mean(axis=1)
    assert realized.mean() > world.b.like_rate.mean() + 0.02


@pytest.mark.parametrize("side", ["a", "b"])
def test_calibrated_like_rates_hit_targets(side):
    world = build_world(CFG, seed=0)
    M, people = (world.P, world.a) if side == "a" else (world.Q, world.b)
    np.testing.assert_allclose(M.mean(axis=1), people.like_rate, atol=1e-4)


def test_pre_drawn_decisions_follow_probabilities():
    world = build_world(CFG, seed=0)
    assert world.DA.mean() == pytest.approx(world.P.mean(), abs=0.01)
    assert world.DB.mean() == pytest.approx(world.Q.mean(), abs=0.01)


def test_same_seed_same_world_across_w():
    lo, hi = build_world(with_w(CFG, 0.3), seed=0), build_world(with_w(CFG, 0.7), seed=0)
    np.testing.assert_array_equal(lo.a.traits, hi.a.traits)
    assert not np.array_equal(lo.P, hi.P)


def test_like_back_bar_drops_until_the_accept_rate_is_reached():
    rng = np.random.default_rng(0)
    logits, likes_me = rng.normal(-2, 1, (50, 80)), rng.random((50, 80))
    cold = 1 / (1 + np.exp(-logits))
    back = like_back_probs(logits, likes_me, accept_rate=0.4)
    assert (likes_me * back).sum() / likes_me.sum() == pytest.approx(0.4, abs=1e-3)
    assert (back > cold).all()
    # Already accepting more than the target: being liked doesn't make anyone pickier.
    np.testing.assert_allclose(like_back_probs(logits, likes_me, accept_rate=0.01), cold, atol=1e-6)


def test_anyone_you_would_like_you_would_like_back():
    world = build_world(CFG, seed=0)
    assert world.DA_back[world.DA].all() and world.DB_back[world.DB].all()
    assert world.DA_back.sum() > world.DA.sum()  # men's bar drops when a woman likes first


def test_high_w_concentrates_likes_on_high_u():
    lo, hi = build_world(with_w(CFG, 0.1), seed=0), build_world(with_w(CFG, 0.9), seed=0)
    # Expected likes received = column sums: side B receives from A via P, A from B via Q.
    for received in (lambda w: w.P.sum(axis=0), lambda w: w.Q.sum(axis=0)):
        assert gini(received(hi)) > gini(received(lo)) + 0.1
    corr = [np.corrcoef(w.P.sum(axis=0), w.b.u)[0, 1] for w in (lo, hi)]
    assert corr[1] > 0.9 and corr[1] > corr[0] + 0.2


def test_like_logits_rows_are_viewers():
    world = build_world(CFG, seed=0)
    P = like_logits(world.a, world.b, np.zeros(world.P.shape), CFG)
    assert P.shape == (world.a.n, world.b.n)

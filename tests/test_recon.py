import numpy as np
import pytest

from rankers.base import MarketState, Swipes
from rankers.recon import (
    ReconRanker,
    bin_traits,
    compatibility,
    preference_profiles,
    reciprocal_score,
)
from sim.config import TRAITS, Config
from sim.market import simulate
from sim.metrics import summarize
from sim.preferences import build_world

CFG = Config(n_per_side=300, days=10)
K = len(TRAITS)


def ready(ranker, world, seed=0):
    ranker.reset(world, np.random.default_rng(seed))
    return ranker


def state(world):
    n = world.cfg.n_per_side
    return MarketState(world, day=0, likes_received={"a": np.zeros(n, int), "b": np.zeros(n, int)})


@pytest.fixture(scope="module")
def world():
    return build_world(CFG, seed=0)


def test_bin_traits_cuts_equal_width_buckets():
    traits = np.array([[0.0, 0.1, 0.3, 0.95, 1.0]])
    np.testing.assert_array_equal(bin_traits(traits, 5), [[0, 0, 1, 4, 4]])  # 1.0: top bucket


def test_preference_profile_is_each_buckets_share_of_likes():
    counts = np.zeros((1, 2, 4))
    counts[0, 0] = [2, 0, 1, 1]
    counts[0, 1] = [0, 0, 0, 3]
    profiles = preference_profiles(counts)
    np.testing.assert_allclose(profiles[0, 0], [0.5, 0, 0.25, 0.25])
    np.testing.assert_allclose(profiles[0, 1], [0, 0, 0, 1])


def test_compatibility_by_hand():
    # Two viewers, two traits, three buckets, three targets. Shapes differ on purpose, so a
    # transposed result can't pass.
    profiles = np.array(
        [
            [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        ]
    )
    target_bins = np.array([[0, 2], [2, 0], [1, 2]])
    # Viewer 0, target 0: (0.5 + 1) / 2. Viewer 1, target 1: (1 + 1) / 2.
    expected = [[0.75, 0.0, 0.75], [0.0, 1.0, 0.0]]
    np.testing.assert_allclose(compatibility(profiles, target_bins), expected)


def test_reciprocal_score_is_the_harmonic_mean():
    x_to_y = np.array([0.5, 1.0, 0.8, 0.0])
    y_to_x = np.array([0.5, 0.25, 0.0, 0.0])
    # 2 · 1 · 0.25 / 1.25 = 0.4. Either side at 0 gives 0, and 0 and 0 gives 0, not nan.
    np.testing.assert_allclose(reciprocal_score(x_to_y, y_to_x), [0.5, 0.4, 0.0, 0.0])


def test_observe_counts_the_buckets_of_everyone_liked(world):
    recon = ready(ReconRanker(), world)
    rng = np.random.default_rng(1)
    m = 500
    swipes = Swipes(
        side=rng.integers(0, 2, m),
        swiper=rng.integers(0, 20, m),  # few swipers, so each one likes many people per batch
        target=rng.integers(0, CFG.n_per_side, m),
        liked=rng.random(m) < 0.5,
    )
    recon.observe(swipes)
    recon.observe(swipes)  # a second day adds to the first, it doesn't replace it

    # The slow, obvious version: one swipe at a time.
    expected = {s: np.zeros_like(recon.counts[s]) for s in "ab"}
    for side, swiper, target, liked in zip(swipes.side, swipes.swiper, swipes.target, swipes.liked):
        me, them = "ab"[side], "ba"[side]
        if liked:
            for k in range(K):
                expected[me][swiper, k, recon.bins[them][target, k]] += 2
    for s in "ab":
        np.testing.assert_array_equal(recon.counts[s], expected[s])


def test_scores_need_both_directions(world):
    recon = ready(ReconRanker(), world)
    a0 = recon.bins["a"][0]  # viewer A0's own buckets
    recon.counts["a"][0] = 1  # A0 likes every bucket equally: compat(A0 → anyone) = 1/5
    recon.counts["b"][1][np.arange(K), a0] = 3  # B1 likes exactly A0's buckets: compat = 1
    recon.counts["b"][2][np.arange(K), (a0 + 1) % CFG.recon_bins] = 3  # B2 likes none: 0

    # Harmonic mean of 1/5 and 1 is 1/3; with a 0 it's 0. (Any tie-breaking noise must be tiny.)
    a_view = recon.scores("a", state(world))
    assert a_view[0, 1] == pytest.approx(1 / 3, abs=1e-3)
    assert a_view[0, 2] == pytest.approx(0, abs=1e-3)
    # Same pairs seen from side B: rows are B viewers, columns are A candidates.
    b_view = recon.scores("b", state(world))
    assert b_view[1, 0] == pytest.approx(1 / 3, abs=1e-3)
    assert b_view[2, 0] == pytest.approx(0, abs=1e-3)


def test_day_zero_lists_differ_between_viewers(world):
    recon = ready(ReconRanker(), world)
    n = CFG.n_per_side
    lists = recon.lists("a", state(world), np.ones((n, n), bool), 10)
    assert len({tuple(row) for row in lists}) > n // 2


def test_recon_runs_in_the_market(world):
    res = simulate(world, ReconRanker())
    assert summarize(world, res)["matches"] > 0

import numpy as np
import pytest

from sim.config import SIDE_A, SIDE_B, TRAITS, Config, classroom, with_w
from sim.population import PEOPLE, make_side

N = 5000
CFG = Config()


def side(side_cfg=SIDE_A, cfg=CFG, seed=0):
    return make_side(side_cfg, cfg, N, np.random.default_rng(seed))


def test_shapes_and_ranges():
    s = side()
    assert s.u.shape == s.w.shape == s.like_rate.shape == s.attention.shape == (N,)
    assert s.traits.shape == s.importance.shape == s.ideals.shape == (N, len(TRAITS))
    assert s.vibe.shape == s.wanted_vibe.shape == (N, CFG.vibe_dims)
    for arr in (s.w, s.traits, s.ideals):
        assert arr.min() >= 0 and arr.max() <= 1
    lo, hi = Config().like_rate_clip
    assert s.like_rate.min() >= lo and s.like_rate.max() <= hi
    assert s.attention.min() >= 5 and s.attention.max() <= 15
    assert s.importance.min() >= 0


def test_same_seed_same_people():
    a, b = side(seed=1), side(seed=1)
    np.testing.assert_array_equal(a.traits, b.traits)
    np.testing.assert_array_equal(a.like_rate, b.like_rate)


@pytest.mark.parametrize("side_cfg", [SIDE_A, SIDE_B])
def test_traits_look_like_the_real_people(side_cfg):
    s, real = side(side_cfg), PEOPLE["sides"][side_cfg.people]
    # Cutting off below 0 and above 1 pulls lopsided traits in a little, so allow for that.
    np.testing.assert_allclose(s.traits.mean(axis=0), real["mean"], atol=0.05)
    np.testing.assert_allclose(s.traits.std(axis=0), real["sd"], atol=0.07)
    corr = np.corrcoef(np.column_stack([s.u, s.traits]).T)  # row 0: with general appeal
    np.testing.assert_allclose(corr, real["corr"], atol=0.08)


def test_people_file_matches_the_trait_list():
    """people.json is written by a script; a trait added to only one of them would misalign."""
    assert PEOPLE["traits"] == list(TRAITS)


def test_vibe_cannot_be_read_off_the_profile():
    s = side()
    corr = np.corrcoef(np.column_stack([s.traits, s.u, s.vibe]).T)[
        -CFG.vibe_dims :, : len(TRAITS) + 1
    ]
    assert np.abs(corr).max() < 0.06


@pytest.mark.parametrize("side_cfg", [SIDE_A, SIDE_B])
def test_like_rate_mean_matches_side_target(side_cfg):
    a, b = side_cfg.like_rate_beta
    assert side(side_cfg).like_rate.mean() == pytest.approx(a / (a + b), abs=0.02)


def test_attractive_people_are_pickier():
    s = side()
    assert np.corrcoef(s.u, s.like_rate)[0, 1] < -0.05


def test_w_sweep_moves_the_same_people():
    lo = side(with_w(Config(), 0.4).side_a)
    hi = side(with_w(Config(), 0.5).side_a)
    unclipped = (lo.w > 0) & (hi.w < 1)
    np.testing.assert_allclose((hi.w - lo.w)[unclipped], 0.1)
    np.testing.assert_array_equal(lo.traits, hi.traits)


def test_with_w_keeps_the_side_gap():
    gap = CFG.side_a.w_mean - CFG.side_b.w_mean
    cfg = with_w(CFG, 0.8)
    assert cfg.side_a.w_mean == 0.8
    assert cfg.side_b.w_mean == pytest.approx(0.8 - gap)


def test_days_follow_exposure_target():
    assert classroom(500).days == 11
    assert classroom(2000).days == 44


def test_classroom_size_is_the_average_side():
    cfg = classroom(500)
    assert (cfg.n_a, cfg.n_b) == (600, 400)

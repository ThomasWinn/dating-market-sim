import numpy as np
import pytest

from sim.calibration import agreement, auc, held_out_shares, mutual, pair_part
from sim.config import Config
from sim.preferences import build_world, visible_fit


def noise(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def test_pair_part_removes_pickiness_and_popularity():
    picky, popular = noise((60, 1), 1), noise((1, 40), 2)
    np.testing.assert_allclose(pair_part(3 + picky + popular), 0, atol=1e-12)


def test_auc_by_hand():
    guess, likes = np.array([0.9, 0.2, 0.6, 0.4]), np.array([True, False, False, True])
    # Yes-no pairs in the right order: 0.9 beats both, 0.4 beats only 0.2. So 3 of 4.
    assert auc(guess, likes) == pytest.approx(0.75)


def test_agreement_is_popularitys_share_within_a_person():
    # Popularity has variance 1 and personal taste has variance 3, so 1 / 4, however picky people are.
    popular, taste = noise((1, 900), 1), np.sqrt(3) * noise((900, 900), 2)
    assert agreement(5 * noise((900, 1), 3) + popular + taste) == pytest.approx(0.25, abs=0.03)


def test_mutual_ignores_popularity():
    a_likes_b, b_likes_a = noise((300, 200), 1), noise((200, 300), 2)
    popular = 5 * noise((1, 200), 3)
    assert mutual(a_likes_b + popular, b_likes_a) == pytest.approx(0, abs=0.02)
    assert mutual(a_likes_b + popular, a_likes_b.T) == pytest.approx(1)


def test_held_out_shares_find_taste_only_when_there_is_some():
    n, m = 400, 400
    rows, cols = np.nonzero(np.random.default_rng(0).random((n, m)) < 0.3)
    taste = noise((n, 2), 1) @ noise((m, 2), 2).T
    popular = noise((1, m), 3)
    random = noise((n, m), 4)
    no_taste = held_out_shares(rows, cols, (popular + random)[rows, cols], (n, m))
    assert no_taste[0] == pytest.approx(0.5, abs=0.05)  # popularity and noise both have variance 1
    assert no_taste[1] < 0.01
    # Taste has variance 2 and noise 1, so at most 2 / 3 can be learned.
    _, learnable = held_out_shares(rows, cols, (popular + random + taste)[rows, cols], (n, m))
    assert 0.5 < learnable < 0.67


def test_simulated_likes_behave_like_real_ones():
    """The targets and their sources are in experiments/02_calibration.py, which also checks the
    learnable share (it needs a bigger market)."""
    world = build_world(Config(n_a=1000, n_b=1000), seed=0)
    sides = [(world.DA, world.a, world.b), (world.DB, world.b, world.a)]
    assert np.mean([agreement(likes) for likes, _, _ in sides]) == pytest.approx(0.30, abs=0.05)
    seen = [
        np.corrcoef(pair_part(likes).ravel(), pair_part(visible_fit(v, t)).ravel())[0, 1] ** 2
        for likes, v, t in sides
    ]
    assert np.mean(seen) == pytest.approx(0.01, abs=0.005)
    assert mutual(world.DA, world.DB) == pytest.approx(0.07, abs=0.02)

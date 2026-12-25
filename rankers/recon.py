"""RECON (Pizzato et al., RecSys 2010): a content-based reciprocal recommender. It learns each
person's taste from the profiles of the people they liked, then recommends people who fit
your taste *and* whose taste you fit.

For viewer x and candidate y on the other side, with K traits:

    pref_x[k, v]  = share of the people x has liked whose trait k is in bucket v
    compat(x → y) = (1 / K) · Σ_k pref_x[k, bucket_y,k]             how well y fits x's taste
    score(x, y)   = 2 / (1 / compat(x → y) + 1 / compat(y → x))      harmonic mean

- RECON's attributes are categories (age band, smoker, ...). Our traits are continuous in
  [0, 1], so each one is cut into recon_bins equal-width buckets first.
- The harmonic mean is high only when both directions are: if either is 0, the score is 0.
- RECON may only use displayed traits and observed swipes. Never read u, w, ideals, P, Q, DA
  or DB from the world.
"""

import numpy as np

from rankers.base import MarketState, Ranker, Swipes
from sim.config import TRAITS
from sim.preferences import OTHER, SIDES


def bin_traits(traits: np.ndarray, n_bins: int) -> np.ndarray:
    """(n, K) traits in [0, 1] -> (n, K) bucket indices in 0..n_bins-1.

    Equal-width buckets: with 5 buckets, [0, 0.2) is bucket 0, [0.2, 0.4) is bucket 1, and so
    on. Watch out: a trait of exactly 1.0 belongs in the top bucket, not a bucket n_bins.
    """
    return np.minimum((traits * n_bins).astype(int), n_bins - 1)


def preference_profiles(counts: np.ndarray) -> np.ndarray:
    """(n, K, n_bins) like counts -> (n, K, n_bins) shares: pref_x[k, v] in the formula.

    counts[x, k, v] = how many of the people x liked have trait k in bucket v. For each
    (x, k), the shares across buckets sum to 1.

    Someone who hasn't liked anyone yet gets uniform shares: no known type, so everyone fits them
    equally. All-zero shares would make every score involving them 0, which keeps them off
    everyone's list until their first like. Uniform shares don't help right away, because people
    with a known type still score higher, but newcomers surface after a few days.
    """
    total = counts.sum(axis=2, keepdims=True)
    uniform = np.full(counts.shape, 1 / counts.shape[2])
    return np.divide(counts, total, out=uniform, where=total > 0)


def compatibility(profiles: np.ndarray, target_bins: np.ndarray) -> np.ndarray:
    """(n_viewers, K, n_bins) profiles, (n_targets, K) target buckets
    -> (n_viewers, n_targets): compat(x → y) from the formula.

    Worked example (tested): two traits, a viewer whose profile is [0.5, 0.5, 0] for trait 0
    and [0, 0, 1] for trait 1, and a target in buckets (0, 2). Compat = (0.5 + 1) / 2 = 0.75.
    """
    n_traits = target_bins.shape[1]
    return sum(profiles[:, k, target_bins[:, k]] for k in range(n_traits)) / n_traits


def reciprocal_score(x_to_y: np.ndarray, y_to_x: np.ndarray) -> np.ndarray:
    """Harmonic mean of the two directions, elementwise. 0 if either direction is 0."""
    total = x_to_y + y_to_x
    return np.divide(2 * x_to_y * y_to_x, total, out=np.zeros(total.shape), where=total > 0)


class ReconRanker(Ranker):
    name = "recon"

    def reset(self, world, rng) -> None:
        super().reset(world, rng)
        n, n_bins = world.cfg.n_per_side, world.cfg.recon_bins
        # Everyone's displayed traits as buckets: bins[s][i, k] = person i's bucket for trait k.
        self.bins = {s: bin_traits(getattr(world, s).traits, n_bins) for s in SIDES}
        # counts[s][i, k, v] = how many of the people i (on side s) liked have trait k in bucket v.
        self.counts = {s: np.zeros((n, len(TRAITS), n_bins)) for s in SIDES}

    def observe(self, swipes: Swipes) -> None:
        """Add one day's likes to self.counts. Called once per day with that day's swipes.

        A swipe is a like when swipes.liked is True. That includes browse likes and inbox
        like-backs (the paper used messages sent; the swipes here don't say which is which).
        swipes.side is 0 when the swiper is on side A, so their target is on side B
        (sim.preferences.OTHER maps "a" to "b" and back).

        One person makes several likes a day, and `counts[rows, ...] += 1` adds only 1 for a
        repeated row, so this uses np.add.at.
        """
        for i, s in enumerate(SIDES):
            mine = (swipes.side == i) & swipes.liked
            swiper, buckets = swipes.swiper[mine], self.bins[OTHER[s]][swipes.target[mine]]
            traits = np.arange(buckets.shape[1])
            np.add.at(self.counts[s], (swiper[:, None], traits[None, :], buckets), 1)

    def scores(self, side: str, state: MarketState) -> np.ndarray:
        """(n_viewers, n_candidates) for viewers on `side`: score(x, y) from the formula.

        On day 0 nobody has liked anyone, so every score ties, and top_k would show everyone the
        same 10 people. The noise breaks ties and is far below any real gap between scores.
        """
        o = OTHER[side]
        x_to_y = compatibility(preference_profiles(self.counts[side]), self.bins[o])
        y_to_x = compatibility(preference_profiles(self.counts[o]), self.bins[side]).T
        return reciprocal_score(x_to_y, y_to_x) + 1e-9 * self.rng.random(x_to_y.shape)

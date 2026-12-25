"""Matrix factorization: learn who likes whom from likes and passes alone.

One model per direction. For viewer i and candidate j:

    logit P̂[i, j] = base + pickiness_i + popularity_j + taste_i · vibe_j

taste_i and vibe_j are `mf_dims` learned numbers per person. Nobody says what they mean. If two
people like the same profiles, they end up with similar tastes, and each gets shown what the other
one liked. That is how it finds what no profile says.

    score(a, b) = P̂[a, b] · Q̂[b, a]                         the chance they like each other

Fitting minimizes, over all swipes so far (y = 1 like, 0 pass):

    Σ log(1 + e^(−(2y − 1) · logit))  +  ½ λ_avg · (pickiness² + popularity²)
                                      +  ½ λ_taste · (|taste|² + |vibe|²)

- The penalties pull everyone toward average until their swipes say otherwise. A newcomer scores like
  an average person, so nobody is hidden for being new.
- With one side's numbers held fixed, the other side's are a logistic regression per person. Each
  sweep solves both sides once, replacing the log loss with a parabola that touches it at the current
  guess and lies above it everywhere else (Jaakkola & Jordan 2000). So no sweep can make things worse:

      weight = tanh(logit / 2) / (2 · logit),   then ridge regression on (y − ½) / weight

- Where the extra matches come from, in points over random (500 / 2,000 per side): knowing who is
  popular 30 / 9, not sending everyone to the same people 31 / 51, and knowing people's taste 14 / 29.
  experiments/04_mf.py measures each part.
- It may only use swipes. Never read traits, u, w, vibes, P, Q or the decisions from the world.
"""

import numpy as np

from rankers.base import MarketState, Ranker, Swipes
from sim.preferences import OTHER, SIDES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(x / 2))


class LikeModel:
    """Chance that each row person likes each column person."""

    def __init__(
        self,
        shape: tuple[int, int],
        rng: np.random.Generator,
        dims: int = 4,
        average_penalty: float = 0.3,
        taste_penalty: float = 0.5,
    ) -> None:
        self.average_penalty, self.taste_penalty = average_penalty, taste_penalty
        self.base = 0.0
        # Column 0 is pickiness (rows) or popularity (columns); the rest are taste or vibe.
        self.rows, self.cols = (np.zeros((n, 1 + dims)) for n in shape)
        self.cols[:, 1:] = rng.normal(0, 0.1, (shape[1], dims))  # all zeros would never move

    def logits(self) -> np.ndarray:
        taste = self.rows[:, 1:] @ self.cols[:, 1:].T
        return self.base + self.rows[:, :1] + self.cols[:, 0] + taste

    def fit(self, seen: np.ndarray, liked: np.ndarray, sweeps: int) -> None:
        """Improve the current numbers. seen and liked are (rows, columns) tables."""
        if not seen.any():
            return
        pull = np.where(seen, liked - 0.5, 0.0)
        for _ in range(sweeps):
            weight = self._weight(seen)
            self.base += (pull - weight * self.logits()).sum() / weight.sum()
            self.rows = self._solve(self._weight(seen), pull, self.cols)
            self.cols = self._solve(self._weight(seen).T, pull.T, self.rows)

    def _weight(self, seen: np.ndarray) -> np.ndarray:
        x = np.abs(self.logits()) + 1e-6  # the formula's limit at 0 is 1/4
        return np.where(seen, np.tanh(x / 2) / (2 * x), 0.0)

    def _solve(self, weight: np.ndarray, pull: np.ndarray, other: np.ndarray) -> np.ndarray:
        """One ridge regression per person, all at once, holding `other` fixed."""
        k = other.shape[1]
        inputs = other.copy()
        inputs[:, 0] = 1  # what multiplies this side's average
        target = pull - weight * (self.base + other[:, 0])
        squares = (inputs[:, :, None] * inputs[:, None, :]).reshape(-1, k * k)
        penalty = np.diag([self.average_penalty] + [self.taste_penalty] * (k - 1))
        left = (weight @ squares).reshape(-1, k, k) + penalty
        return np.linalg.solve(left, (target @ inputs)[..., None])[..., 0]


class MFRanker(Ranker):
    name = "mf"

    def reset(self, world, rng) -> None:
        super().reset(world, rng)
        cfg = world.cfg
        shapes = {s: (world.n(s), world.n(OTHER[s])) for s in SIDES}
        self.seen = {s: np.zeros(shapes[s], bool) for s in SIDES}  # [swiper, target]
        self.liked = {s: np.zeros(shapes[s], bool) for s in SIDES}
        self.models = {
            s: LikeModel(shapes[s], rng, cfg.mf_dims, cfg.mf_average_penalty, cfg.mf_taste_penalty)
            for s in SIDES
        }

    def observe(self, swipes: Swipes) -> None:
        """Every night: add the day's likes and passes, then refit from yesterday's numbers."""
        for i, s in enumerate(SIDES):
            mine = swipes.side == i
            pair = swipes.swiper[mine], swipes.target[mine]
            self.seen[s][pair] = True
            self.liked[s][pair] = swipes.liked[mine]
            self.models[s].fit(self.seen[s], self.liked[s], self.world.cfg.mf_sweeps)

    def chances(self, side: str) -> np.ndarray:
        """(n, n_other): the model's guess that each person on `side` would like each candidate."""
        return _sigmoid(self.models[side].logits())

    def scores(self, side: str, state: MarketState) -> np.ndarray:
        # The noise only breaks ties: on day 0 the model thinks everyone is the same.
        score = self.chances(side) * self.chances(OTHER[side]).T
        return score + 1e-9 * self.rng.random(score.shape)


class OneSidedMFRanker(MFRanker):
    """The same model, but ranking only by who you'd like. For measuring what the other half adds."""

    name = "mf_one_sided"

    def scores(self, side: str, state: MarketState) -> np.ndarray:
        score = self.chances(side)
        return score + 1e-9 * self.rng.random(score.shape)


class ShuffledMFRanker(MFRanker):
    """A control: the same model, but everyone is served with some other person's learned taste.

    Personal lists help even when they're wrong, because they stop everyone from liking the same few
    people. What the real model makes beyond this one is what knowing people's taste is worth.
    """

    name = "mf_shuffled"

    def reset(self, world, rng) -> None:
        super().reset(world, rng)
        self.someone = {s: rng.permutation(world.n(s)) for s in SIDES}

    def chances(self, side: str) -> np.ndarray:
        m = self.models[side]
        taste = m.rows[self.someone[side], 1:] @ m.cols[:, 1:].T
        return _sigmoid(m.base + m.rows[:, :1] + m.cols[:, 0] + taste)

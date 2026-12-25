"""True preferences: P[a, b] = chance A likes B, Q[b, a] = chance B likes A.

The chain for viewer A looking at target B (Q is the same with the sides swapped):

    taste(A→B) = Σ_{k ∈ ideal-point}    imp_A,k · (1 − |ideal_A,k − trait_B,k|)   my type
               + Σ_{k ∈ more-is-better} imp_A,k · trait_B,k                     fitter

    score(A→B) = w_A · z(u)_B  +  (1 − w_A) · z_row(taste)_A,B  +  chem(A, B)

        z(u)      u standardized over all targets (mean 0, SD 1)
        z_row     taste standardized within A's row, so every viewer's fit has SD 1
        chem      Normal(0, σ_c²), one draw per pair, shared: chem(B, A) = chem(A, B)

    P[A, B]    = sigmoid((score(A→B) − θ_A) / T),      sigmoid(x) = 1 / (1 + e^−x)
    θ_A        = the value with  mean over B of P[A, B] = like_rate_A   (bisection, per row)
    D_A[A, B]  = 1 if U(0, 1) < P[A, B]                the decision itself, drawn once

Symbols -> config: T = temp, σ_c = chemistry_sd. w, imp, ideal, u, like_rate come from
population.py.

How the knobs interact (measured at 500/side unless noted):
- w: share of weight on universal appeal. Raising side A's average from 0.1 to 0.9 raises the
  Gini of expected likes received (A→B) from 0.27 to 0.42, and likes start tracking u
  (corr 0.48 -> 0.97). Both parts are z-scored first, so w = 0.6 really means 60% appeal.
- imp on more-is-better traits: everyone ranks fitness and ambition the same way, so they act
  like a second u inside "type". At the plan's weights they were 78% of taste variance and w
  barely changed concentration; at the current weights they're about 18%.
- T: how sharp a decision is. As T → 0, P becomes a hard 0/1 cutoff at θ. A large T blurs
  decisions toward a coin flip near θ. T is also why a plain quantile θ overshoots: at
  T = 0.3, side B's 10.3% target came out at 14.3% before calibration.
- like_rate only moves the bar θ. It never changes who ranks above whom for a viewer.
- σ_c: one-off clicks no trait predicts. Because it's shared, mutual interest is a little
  more likely than independent draws would give.

Everything is computed once per world, fully vectorized. Loops run over the 5 traits or over
bisection steps, never over pairs.
"""

from dataclasses import dataclass

import numpy as np

from sim.config import Config
from sim.population import Side, make_side

# Every random part of a run gets its own stream, so changing one part (say, the ranker)
# doesn't shift the draws behind another (say, the people).
# "patience" is unused now, but stays in the list so the other streams keep their seeds.
STREAMS = ("pop_a", "pop_b", "chemistry", "decisions", "patience", "ranker")


def rng_for(seed: int, stream: str) -> np.random.Generator:
    child = np.random.SeedSequence(seed).spawn(len(STREAMS))[STREAMS.index(stream)]
    return np.random.default_rng(child)


def visible_fit(viewers: Side, targets: Side) -> np.ndarray:
    """(n_viewers, n_targets): how close each target's profile is to each viewer's ideal."""
    out = np.zeros((viewers.n, targets.n))
    for k in range(targets.traits.shape[1]):
        closeness = 1 - np.abs(viewers.ideals[:, k, None] - targets.traits[None, :, k])
        out += viewers.importance[:, k, None] * closeness
    return out


def hidden_fit(viewers: Side, targets: Side) -> np.ndarray:
    """(n_viewers, n_targets): how much each target has the vibe each viewer goes for."""
    return viewers.wanted_vibe @ targets.vibe.T


def _z(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    return (x - x.mean(axis=axis, keepdims=True)) / x.std(axis=axis, keepdims=True)


def scores(viewers: Side, targets: Side, chemistry: np.ndarray, cfg: Config) -> np.ndarray:
    # Standardize every part so that w and v really are shares. Without this, whichever part has
    # the larger raw spread would dominate.
    appeal = _z(targets.u)[None, :]
    v = cfg.visible_share
    kind = np.sqrt(v) * _z(visible_fit(viewers, targets), axis=1)
    kind += np.sqrt(1 - v) * _z(hidden_fit(viewers, targets), axis=1)
    w = viewers.w[:, None]
    return w * appeal + (1 - w) * kind + chemistry


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(x / 2))  # same as 1 / (1 + e^-x), without overflow warnings


def quantile_thresholds(score: np.ndarray, like_rate: np.ndarray) -> np.ndarray:
    """Per-row cut so that each viewer's top `like_rate` share of scores sit above it."""
    ordered = np.sort(score, axis=1)
    idx = ((1 - like_rate) * (score.shape[1] - 1)).astype(int)
    return ordered[np.arange(len(score)), idx]


def calibrated_thresholds(
    score: np.ndarray, like_rate: np.ndarray, temp: float, iters: int = 40
) -> np.ndarray:
    """Per-row threshold so that mean(sigmoid((score - thr) / temp)) equals like_rate exactly.

    The quantile cut alone overshoots: people just below it still get a decent like chance
    from the sigmoid, and for picky people there are many more of those than people above it.
    The mean like chance falls as the threshold rises, so bisection on each row finds the
    exact value. All rows are bisected at once.
    """
    lo = score.min(axis=1) - 20 * temp  # like chance ~1 here: too low
    hi = score.max(axis=1) + 20 * temp  # like chance ~0 here: too high
    for _ in range(iters):
        mid = (lo + hi) / 2
        too_many = _sigmoid((score - mid[:, None]) / temp).mean(axis=1) > like_rate
        lo = np.where(too_many, mid, lo)
        hi = np.where(too_many, hi, mid)
    return (lo + hi) / 2


def like_logits(viewers: Side, targets: Side, chemistry: np.ndarray, cfg: Config) -> np.ndarray:
    """Log-odds of each viewer liking each target while browsing."""
    s = scores(viewers, targets, chemistry, cfg)
    return (s - calibrated_thresholds(s, viewers.like_rate, cfg.temp)[:, None]) / cfg.temp


def like_back_probs(logits: np.ndarray, likes_me: np.ndarray, accept_rate: float) -> np.ndarray:
    """Chance of liking someone back once they've liked you: the same preferences with a lower bar.

    likes_me[i, j] is the chance j likes i. One shift for the whole side, found by bisection, makes
    accept_rate the share of likes received that would be returned. The shift is never negative.
    """
    lo, hi = 0.0, 30.0
    for _ in range(40):
        mid = (lo + hi) / 2
        rate = (likes_me * _sigmoid(logits + mid)).sum() / likes_me.sum()
        lo, hi = (mid, hi) if rate < accept_rate else (lo, mid)
    return _sigmoid(logits + lo)


SIDES = ("a", "b")
OTHER = {"a": "b", "b": "a"}
SIDE_ID = {"a": 0, "b": 1}


@dataclass(frozen=True)
class World:
    """The people and their true preferences. Built once, then shared by every ranker."""

    cfg: Config
    seed: int
    a: Side
    b: Side
    P: np.ndarray  # (n_a, n_b) chance A likes B while browsing
    Q: np.ndarray  # (n_b, n_a) chance B likes A while browsing
    P_back: np.ndarray  # (n_a, n_b) chance A likes B back after B liked A. Never below P
    Q_back: np.ndarray  # (n_b, n_a) chance B likes A back after A liked B. Never below Q
    # Each person's answer about each other person, drawn once. Every view still has the true
    # probability, but looking twice gives the same answer, and every ranker faces the same
    # coin flips, so differences between rankers are about ranking, not luck. One draw decides
    # both answers, so anyone you'd like while browsing you'd also like back.
    DA: np.ndarray  # (n_a, n_b) bool: A would like B
    DB: np.ndarray  # (n_b, n_a) bool: B would like A
    DA_back: np.ndarray  # (n_a, n_b) bool: A would like B back
    DB_back: np.ndarray  # (n_b, n_a) bool: B would like A back

    def n(self, side: str) -> int:
        return self.a.n if side == "a" else self.b.n

    def probs(self, side: str) -> np.ndarray:
        """Like chances oriented [viewer on `side`, candidate on the other side]."""
        return self.P if side == "a" else self.Q

    def back_probs(self, side: str) -> np.ndarray:
        """Like-back chances oriented [person on `side`, the one who liked them]."""
        return self.P_back if side == "a" else self.Q_back


def build_world(cfg: Config, seed: int) -> World:
    a = make_side(cfg.side_a, cfg, cfg.n_a, rng_for(seed, "pop_a"))
    b = make_side(cfg.side_b, cfg, cfg.n_b, rng_for(seed, "pop_b"))

    # One-off chemistry, shared: if A and B click, it shows up in both directions.
    chemistry = rng_for(seed, "chemistry").normal(0, cfg.chemistry_sd, (a.n, b.n))
    a_logits = like_logits(a, b, chemistry, cfg)
    b_logits = like_logits(b, a, chemistry.T, cfg)
    P, Q = _sigmoid(a_logits), _sigmoid(b_logits)
    P_back = like_back_probs(a_logits, Q.T, cfg.side_a.accept_rate)
    Q_back = like_back_probs(b_logits, P.T, cfg.side_b.accept_rate)

    rng = rng_for(seed, "decisions")
    a_draw, b_draw = rng.random(P.shape), rng.random(Q.shape)
    return World(
        cfg,
        seed,
        a,
        b,
        P=P,
        Q=Q,
        P_back=P_back,
        Q_back=Q_back,
        DA=a_draw < P,
        DB=b_draw < Q,
        DA_back=a_draw < P_back,
        DB_back=b_draw < Q_back,
    )

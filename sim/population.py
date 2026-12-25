"""Generate one side of the market: what's on people's profiles, plus the hidden variables behind
their choices.

For each person i on a side (every draw independent across people):

    (u_i, z_i,1..K) ~ Normal(0, C)                               C from people.json, per side
    u_i                                                          general appeal (hidden)
    trait_i,k    = clip(mean_k + sd_k · z_i,k, 0, 1)             on the profile
    ideal_i,k    = ρ · trait_i,k + (1 − ρ) · trait of a random   the trait value they'd like
                   person on the other side                       best (hidden)
    imp_i,k      ~ U(0, 2)                                       care about trait k (hidden)
    vibe_i       ~ Normal(0, I), 4 numbers                       what a profile can't say (hidden)
    wanted_i     ~ Normal(0, I), 4 numbers                       the vibe they go for (hidden)
    w_i          = clip(w̄ + s · U(-1, 1), 0, 1)                  appeal-vs-type weight (hidden)
    like_rate_i  = clip(Beta(a, b) + δ · u_i, lo, hi)            pickiness (hidden)
    attention_i  ~ integer in [lo, hi]                           likes reviewed/day (hidden)

Symbols -> config: w̄ = SideConfig.w_mean, s = w_spread, ρ = ideal_self_similarity,
(a, b) = like_rate_beta, δ = like_rate_u_shift, (lo, hi) = like_rate_clip / attention.

How the pieces interact:
- C is measured, so traits overlap the way they do in real people (arts and reading go together)
  and hint at general appeal only as much as they really do. The strongest hint is how often
  someone goes out: 0.28 for men, 0.13 for women. Swipes say far more about appeal than profiles.
- vibe and wanted_vibe are independent of everything on the profile. A ranker can only find them
  through who likes whom: people with the same wanted_vibe like the same people.
- (a, b), δ: E[like_rate] = a / (a + b) = 0.40 on side A, 0.10 on side B. The δ·u shift
  averages out but ties pickiness to appeal: corr(u, like_rate) = −0.24 on A and −0.70 on B,
  because B's Beta is so narrow (SD ≈ 0.047) that the shift dominates its spread.
- s: the U(-1, 1) offset is drawn once per person, so sweeping w̄ shifts the same people.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.config import Config, SideConfig

# Written by experiments/fit_people.py from the Columbia speed dating data.
PEOPLE = json.loads(Path(__file__).with_name("people.json").read_text())
OTHER_PEOPLE = {"men": "women", "women": "men"}


@dataclass(frozen=True)
class Side:
    u: np.ndarray  # (n,) general appeal. Hidden: users react to it, models never see it
    w: np.ndarray  # (n,) appeal-vs-type weight. Hidden
    traits: np.ndarray  # (n, K) displayed on the profile, in [0, 1]
    ideals: np.ndarray  # (n, K) hidden ideal value for each trait
    importance: np.ndarray  # (n, K) hidden weight on each trait
    vibe: np.ndarray  # (n, vibe_dims) hidden: what a profile can't say
    wanted_vibe: np.ndarray  # (n, vibe_dims) hidden: the vibe this person goes for
    like_rate: np.ndarray  # (n,) hidden target share of profiles this person likes
    attention: np.ndarray  # (n,) hidden number of incoming likes reviewed per day

    @property
    def n(self) -> int:
        return len(self.u)


def draw_people(people: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(u, traits) for n made-up people who look like the real ones on average."""
    real = PEOPLE["sides"][people]
    z = rng.standard_normal((n, len(real["corr"]))) @ np.linalg.cholesky(real["corr"]).T
    return z[:, 0], np.clip(np.array(real["mean"]) + np.array(real["sd"]) * z[:, 1:], 0, 1)


def make_side(side_cfg: SideConfig, cfg: Config, n: int, rng: np.random.Generator) -> Side:
    u, traits = draw_people(side_cfg.people, n, rng)
    _, someone = draw_people(OTHER_PEOPLE[side_cfg.people], n, rng)
    rho = cfg.ideal_self_similarity
    ideals = rho * traits + (1 - rho) * someone
    importance = rng.uniform(0, 2, traits.shape)

    vibe, wanted_vibe = rng.standard_normal((2, n, cfg.vibe_dims))

    # Drawing the offset once (instead of drawing w directly) means a w sweep moves the
    # same people up and down, rather than re-shuffling who is looks-driven.
    w = np.clip(side_cfg.w_mean + side_cfg.w_spread * rng.uniform(-1, 1, n), 0, 1)

    a, b = side_cfg.like_rate_beta
    like_rate = np.clip(rng.beta(a, b, n) + cfg.like_rate_u_shift * u, *cfg.like_rate_clip)

    lo, hi = side_cfg.attention
    attention = rng.integers(lo, hi + 1, n)

    return Side(u, w, traits, ideals, importance, vibe, wanted_vibe, like_rate, attention)

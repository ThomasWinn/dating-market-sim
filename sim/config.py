"""Every number in the simulator lives here. All defaults are placeholders until calibration.

Asymmetric vs. symmetric is not a switch: it's just per-side numbers. `symmetric(cfg)` copies
side A onto side B and evens out the headcount.
"""

from dataclasses import dataclass, replace

# Displayed traits, in column order. The first three are "closer to my ideal is better";
# the last two are "more is better".
TRAITS = ("intent", "travel", "religiosity", "fitness", "ambition")
IDEAL_POINT = (0, 1, 2)
MORE_IS_BETTER = (3, 4)
FITNESS = 3


@dataclass(frozen=True)
class SideConfig:
    # Formulas using these are in population.py and preferences.py.
    w_mean: float  # w̄: average weight on appeal u. Higher = everyone wants the same people
    like_rate_beta: tuple[float, float]  # (a, b): mean like-rate a / (a + b), before the u shift
    importance: tuple[float, float, float, float, float]  # avg weight per trait (TRAITS order).
    # Big weights on fitness / ambition act like a second universal score (see note below).
    w_spread: float = 0.15  # s: each person's w is w̄ ± up to s
    attention: tuple[int, int] = (5, 15)  # likes read per day. Lower = more likes die unread


# Side A (men) likes more often and weights looks more; side B (women) is pickier and weights ambition more.
#
# The plan's importances were (1, 1, 1, 2, 1) for A and (1, 1, 1, 1.8, 1.3) for B. Those made
# 78% of each person's taste variance come from fitness and ambition, which everyone ranks the
# same way, so "type" acted as a second universal score and the w sweep came out flat (Gini of
# likes received 0.38 at w = 0.1 vs 0.41 at w = 0.9). The two more-is-better weights below
# keep the same pattern, scaled down 4x, which brings that share to about 18%.
#
# Swiping is mostly superficial: in speed-dating data (Fisman et al. 2006) physical
# attractiveness is the strongest predictor of a "yes", more so for men, and in online dating
# (Hitsch, Hortaçsu & Ariely 2010) looks matter most. So both sides lean on looks (w > 0.5),
# side A more than side B. The plan's defaults were 0.6 and 0.5.
SIDE_A = SideConfig(w_mean=0.75, like_rate_beta=(2, 3), importance=(1.0, 1.0, 1.0, 0.5, 0.25))
SIDE_B = SideConfig(w_mean=0.6, like_rate_beta=(4, 36), importance=(1.0, 1.0, 1.0, 0.45, 0.325))


@dataclass(frozen=True)
class Config:
    # About 60% of Hinge users are men, by third-party estimates (Hinge doesn't publish it).
    n_a: int = 600  # men
    n_b: int = 400  # women
    days: int = 12
    side_a: SideConfig = SIDE_A
    side_b: SideConfig = SIDE_B

    # Population (formulas in population.py)
    ideal_self_similarity: float = 0.5  # ρ: ideal = ρ·own + (1 − ρ)·random. Higher = "like me"
    importance_jitter: float = 0.3  # each person's importance is the side average × U(0.7, 1.3)
    fitness_u_corr: float = 0.6  # c: higher = fitness reveals more of hidden appeal u, like
    # a photo would. Plan default was 0.4
    like_rate_u_shift: float = -0.05  # δ per SD of u. More negative = attractive people pickier
    like_rate_clip: tuple[float, float] = (0.02, 0.9)

    # True preferences (formulas in preferences.py)
    temp: float = 0.3  # T: lower = sharper yes/no, higher = closer to a coin flip near the bar
    chemistry_sd: float = 0.2  # σ_c: higher = more one-off clicks that no trait predicts

    # Browsing: everyone looks at their whole list unless they hit the like cap first.
    list_len: int = 10
    like_cap: int = 8  # likes per day; liking back is free. Binds side A on about 9% of days

    # Rankers
    explore_frac: float = 0.1  # share of popularity / Elo slots filled at random (every 10th)
    elo_start: float = 1500.0
    elo_k: float = 32.0  # K: most a rating can move per swipe. Higher = faster but noisier
    recon_bins: int = 5  # RECON cuts each trait into this many equal-width buckets


# Exposure target: the share of the other side an average user sees while browsing over a
# whole run. Days are derived from it so results stay comparable across market sizes.
# Inbox reviews add more on top (about 7 points for side B), so the target leaves room.
CLASSROOM_EXPOSURE = 0.22


def days_for_exposure(n_per_side: int, views_per_day: float, exposure: float) -> int:
    return max(1, int(exposure * n_per_side / views_per_day))


def classroom(n: int = 500) -> Config:
    """`n` is the average side: classroom(500) is 1,000 people, 600 men and 400 women."""
    n_a = round(2 * n * Config.n_a / (Config.n_a + Config.n_b))
    return Config(
        n_a=n_a, n_b=2 * n - n_a, days=days_for_exposure(n, Config.list_len, CLASSROOM_EXPOSURE)
    )


def with_w(cfg: Config, a_mean: float) -> Config:
    """Move both sides' average w together, keeping the gap between them (the w sweep)."""
    gap = cfg.side_a.w_mean - cfg.side_b.w_mean
    return replace(
        cfg,
        side_a=replace(cfg.side_a, w_mean=a_mean),
        side_b=replace(cfg.side_b, w_mean=a_mean - gap),
    )


def symmetric(cfg: Config) -> Config:
    n = (cfg.n_a + cfg.n_b) // 2
    return replace(cfg, side_b=cfg.side_a, n_a=n, n_b=n)

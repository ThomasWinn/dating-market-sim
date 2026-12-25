"""Every number in the simulator lives here, except the trait averages in people.json. Traits,
preferences, accept rates and headcounts are calibrated against real data; like rates, attention and
list rules are still placeholders.

Asymmetric vs. symmetric is not a switch: it's just per-side numbers. `symmetric(cfg)` copies
side A onto side B and evens out the headcount.
"""

from dataclasses import dataclass, replace

# Displayed traits, in column order, each scaled to [0, 1]. Averages, spreads and correlations are in
# people.json, measured by experiments/fit_people.py.
TRAITS = (
    "age",
    "serious",  # wants something serious
    "religion",  # how much a partner's religion matters
    "going out",
    "ambition",
    "exercise",
    "hiking",
    "arts",
    "music",
    "gaming",
    "reading",
    "nightlife",
)
AGE_RANGE = (18, 45)  # years at 0 and at 1


@dataclass(frozen=True)
class SideConfig:
    # Formulas using these are in population.py and preferences.py.
    people: str  # "men" or "women": whose averages to draw traits from
    w_mean: float  # w̄: average weight on appeal u. Higher = everyone wants the same people
    like_rate_beta: tuple[float, float]  # (a, b): mean like-rate a / (a + b), before the u shift
    accept_rate: float  # share of likes received they'd return, over every possible sender
    w_spread: float = 0.15  # s: each person's w is w̄ ± up to s
    attention: tuple[int, int] = (5, 15)  # likes read per day. Lower = more likes die unread


# Side A (men) likes more often; side B (women) is pickier. Both like rates are placeholders: no
# source we have measures free swipes on an app. Accept rates are from Celdir et al. (243,000 users
# of a Korean app, where sending a message cost money): 40.6% for men, 9.2% for women. That is what
# you see in a run. The settings differ a little because pairs who both like each other while
# browsing tend to be settled by whoever saw the other first, which changes whose likes are left.
# w, visible_share, temp and chemistry_sd were fitted together: experiments/02_calibration.py.
SIDE_A = SideConfig(people="men", w_mean=0.68, like_rate_beta=(2, 3), accept_rate=0.425)
SIDE_B = SideConfig(people="women", w_mean=0.72, like_rate_beta=(4, 36), accept_rate=0.085)


@dataclass(frozen=True)
class LifeConfig:
    """People joining late, conversations and people leaving. The rules are in life.py."""

    newcomer_share: float = 0.1  # guess. 0 = everyone is there from the start
    join_day: int = 3  # guess. Counted from 0, so this is day 4
    # Tyson et al. 2016: 21% of women and 7% of men write to a match, so someone does
    # 1 − 0.79 · 0.93 = 26.5% of the time. Zhang & Yasseri 2016: 51% of conversations go both ways.
    talk_rate: float = 0.135  # 0.265 · 0.51. 0 = no conversations, so no couples either
    number_rate: float = 0.19  # conversations that reach a phone number (Zhang & Yasseri 2016)
    chat_days: int = 2  # guess: days from the match to swapping numbers
    patience: tuple[int, int] | None = (4, 9)  # guess: quiet days before quitting. None = never


@dataclass(frozen=True)
class Config:
    # About 60% of Hinge users are men, by third-party estimates (Hinge doesn't publish it).
    n_a: int = 600  # men
    n_b: int = 400  # women
    days: int = 12
    side_a: SideConfig = SIDE_A
    side_b: SideConfig = SIDE_B
    life: LifeConfig | None = None  # None = the basic market

    # Population (formulas in population.py)
    ideal_self_similarity: float = 0.5  # ρ: ideal = ρ·own + (1 − ρ)·random. Higher = "like me"
    vibe_dims: int = 4  # numbers behind each person's hidden vibe. More = harder to learn
    like_rate_u_shift: float = -0.05  # δ per SD of u. More negative = attractive people pickier
    like_rate_clip: tuple[float, float] = (0.02, 0.9)

    # True preferences (formulas in preferences.py)
    visible_share: float = 0.25  # v: share of "type" that comes from the profile, not the vibe
    temp: float = 0.25  # T: lower = sharper yes/no, higher = closer to a coin flip near the bar
    chemistry_sd: float = 0.32  # σ_c: higher = more one-off clicks that no trait predicts

    # Browsing: everyone looks at their whole list unless they hit the like cap first.
    list_len: int = 10
    like_cap: int = 8  # likes per day; liking back is free. Binds side A on about 9% of days

    # Rankers
    explore_frac: float = 0.1  # share of popularity / Elo slots filled at random (every 10th)
    elo_start: float = 1500.0
    elo_k: float = 32.0  # K: most a rating can move per swipe. Higher = faster but noisier
    recon_bins: int = 5  # RECON cuts each trait into this many equal-width buckets
    # Matrix factorization: chosen by matches made on seeds 100 and up, at 500 and 2,000 per side.
    mf_dims: int = 4  # taste dimensions matrix factorization learns per person
    mf_average_penalty: float = 0.3  # λ_avg: higher = slower to believe someone is popular or picky
    mf_taste_penalty: float = 0.5  # λ_taste: higher = slower to believe someone has a type
    mf_sweeps: int = 5  # refitting steps per night, starting from yesterday's numbers
    # Two-tower: chosen the same way.
    tt_id_dims: int = 16  # learned numbers per person, per tower
    tt_dims: int = 6  # taste dimensions each tower puts out
    # Rounds of letting a tower's inputs interact. Hinge uses them. Here they lose matches, because
    # nobody in this simulator has a taste that depends on combinations of their own traits.
    tt_cross_layers: int = 0
    tt_average_penalty: float = 0.3  # like λ_avg, but pulling toward what the profile suggests
    tt_taste_penalty: float = 0.5  # like λ_taste, the same way
    tt_weight_penalty: float = 1.0  # higher = slower to believe a trait matters
    tt_match_weight: float = 0.3  # λ: how much predicting matches counts next to predicting likes
    tt_unknown_share: float = 0.05  # share of people whose ID is hidden in each training step
    tt_learning_rate: float = 0.03
    tt_steps: int = 50  # training steps per night, starting from yesterday's numbers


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

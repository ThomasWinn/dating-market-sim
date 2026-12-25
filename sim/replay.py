"""Save finished runs for the browser viewer: every profile shown, every like, and why each
profile was shown.

The reason is two numbers per profile shown, r1 and r2, from what the ranker knew that morning.
x is the viewer and y is the person shown:

    random              0, 0
    popularity          likes y had received, 0
    elo                 x's rating percentile, y's rating percentile
    recon               compat(x → y), compat(y → x)
    mf                  its guess that x likes y, its guess that y likes x
    two_tower           its guess that x likes y, its guess that y likes x back
    one_sided_oracle    P(x likes y), 0
    reciprocal_oracle   P(x likes y), P(y likes x back)

RECON knows nobody's type until their first like. Its reason for that direction is None.

profile_fit and hidden_fit say how well y suits x's type, as a percentile among everyone x could
see: 1 is the best. Both are the truth from the simulator, so they show what a ranker missed.

With real life on (sim/life.py), `life` says when each person joined and left (-1 = never) and why, and
what became of each match. people.json adds everyone's results under every ranker.

Recording never draws from the ranker's random generator, so a recorded run is identical to an
unrecorded one.
"""

import json
from pathlib import Path

import numpy as np

from rankers.base import MarketState, Ranker, exploration_slots
from rankers.recon import compatibility, preference_profiles
from sim.config import AGE_RANGE, TRAITS, Config
from sim.market import simulate
from sim.metrics import summarize
from sim.preferences import (
    OTHER,
    SIDE_ID,
    SIDES,
    World,
    build_world,
    hidden_fit,
    visible_fit,
)
from sim.runner import RANKERS

# (name, label, blurb), in the order the viewer's picker lists them.
CATALOG = [
    ("random", "Random", "Shows people in a random order. The baseline to beat."),
    ("popularity", "Popularity", "Shows whoever has the most likes first."),
    ("elo", "Elo", "Shows people whose rating is similar to yours."),
    (
        "recon",
        "RECON",
        "Learns your type from who you've liked, and shows people who fit both ways.",
    ),
    (
        "mf",
        "Matrix factorization",
        "Learns hidden taste from everyone's likes and passes, and shows likely matches.",
    ),
    (
        "two_tower",
        "Two-tower",
        "Hinge's design: learns from profiles, swipes and like-backs, and shows likely matches.",
    ),
    (
        "one_sided_oracle",
        "One-sided (cheating)",
        "Knows exactly who you'd like, but ignores whether they'd like you.",
    ),
    (
        "reciprocal_oracle",
        "Reciprocal (cheating)",
        "Knows both sides' true preferences and shows your likeliest matches.",
    ),
]

SUMMARY = (
    "matches",
    "zero_match_pct",
    "dead_like_share",
    "chats",
    "couples",
    "a_quit_pct",
    "b_quit_pct",
    "newcomer_first_day",
    "newcomer_matches",
    "regular_matches",
)
LIFE_PER_PERSON = ("joined", "left", "why")
TABLES = {
    "browse": ("side", "shown", "liked"),
    "inbox": ("side", "recipient", "sender", "liked_back"),
}


def midrank_percentile(x: np.ndarray) -> np.ndarray:
    """(count below + half the count equal, itself included) / n. Ties share one percentile."""
    s = np.sort(x)
    return (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right")) / (2 * len(x))


def _fit_percentiles(world: World, fit) -> dict[str, np.ndarray]:
    """[viewer, candidate] per side: the candidate's percentile in that viewer's row."""
    out = {}
    for s in SIDES:
        x = fit(getattr(world, s), getattr(world, OTHER[s]))
        out[s] = (np.argsort(np.argsort(x, axis=1), axis=1) + 0.5) / x.shape[1]
    return out


def _reasons(ranker: Ranker, side: str, state: MarketState) -> tuple[np.ndarray, np.ndarray]:
    """r1 and r2 for every (viewer, candidate) pair, each broadcastable to
    (n_viewers, n_candidates)."""
    other, zero = OTHER[side], np.zeros((1, 1))
    match ranker.name:
        case "random":
            return zero, zero
        case "popularity":
            # The market adds to likes_received in place later today, so copy it now.
            return state.likes_received[other][None, :].copy(), zero
        case "elo":
            me, them = (midrank_percentile(ranker.rating[s]) for s in (side, other))
            return me[:, None], them[None, :]
        case "recon":
            # NaN where the person whose taste it is hasn't liked anyone yet.
            fit = {}
            for s in SIDES:
                counts = ranker.counts[s]
                fit[s] = compatibility(preference_profiles(counts), ranker.bins[OTHER[s]])
                fit[s][counts.sum(axis=(1, 2)) == 0] = np.nan
            return fit[side], fit[other].T
        case "mf":
            return ranker.chances(side), ranker.chances(other).T
        case "two_tower":
            return ranker.chances(side)
        case "one_sided_oracle":
            return state.world.probs(side), zero
        case "reciprocal_oracle":
            return state.world.probs(side), state.world.back_probs(other).T
    raise ValueError(f"No reason defined for ranker {ranker.name!r}")


def build_replay(world: World, ranker: Ranker) -> dict:
    """Run the ranker and return everything the viewer needs, ready for JSON."""
    cfg, n = world.cfg, [world.a.n, world.b.n]
    reasons = np.zeros((cfg.days, 2, max(n), cfg.list_len, 2))  # [day, side, viewer, position]
    lists = ranker.lists

    def lists_with_reasons(side, state, eligible, k):
        shown = lists(side, state, eligible, k)
        rows = np.arange(len(shown))[:, None]
        for i, r in enumerate(_reasons(ranker, side, state)):
            today = np.broadcast_to(r, eligible.shape)[rows, shown]
            reasons[state.day, SIDE_ID[side], : len(shown), :, i] = today
        return shown

    ranker.lists = lists_with_reasons
    res = simulate(world, ranker)

    b = res.browse
    r = reasons[b["day"], b["side"], b["viewer"], b["position"]].round(4)
    r1, r2 = np.where(np.isnan(r), None, r).T.tolist()  # JSON has no NaN
    fits = {}
    for name, fit in (("profile_fit", visible_fit), ("hidden_fit", hidden_fit)):
        pct, shown_fit = _fit_percentiles(world, fit), np.zeros(len(b["day"]))
        for s in SIDES:
            mine = b["side"] == SIDE_ID[s]
            shown_fit[mine] = pct[s][b["viewer"][mine], b["shown"][mine]]
        fits[name] = shown_fit.round(2).tolist()
    summary = summarize(world, res)
    life = {}
    if res.life:
        who = {k: [getattr(res.life, k)[s].tolist() for s in SIDES] for k in LIFE_PER_PERSON}
        life = {"life": who | {"chats": {k: v.tolist() for k, v in res.life.chats.items()}}}
    return {
        "ranker": ranker.name,
        "n": n,
        "seed": world.seed,
        "summary": {k: summary[k] for k in SUMMARY if k in summary},
        "explore_slots": exploration_slots(cfg.list_len, cfg.explore_frac)
        if ranker.explore
        else [],
        "browse": {k: v.astype(int).tolist() for k, v in b.items()} | {"r1": r1, "r2": r2} | fits,
        "inbox": {k: v.astype(int).tolist() for k, v in res.inbox.items()},
    } | life


def results(replay: dict) -> dict:
    """One ranker's results: its summary, and per side how each person did."""
    browse, inbox = ({k: np.array(replay[t][k]) for k in keys} for t, keys in TABLES.items())
    out = {"summary": replay["summary"], "matches": [], "likes": [], "shown": []}
    backs = inbox["liked_back"] == 1
    for side, n in enumerate(replay["n"]):
        to_me = browse["side"] == 1 - side
        mine = inbox["side"] == side
        given, got = inbox["recipient"][backs & mine], inbox["sender"][backs & ~mine]
        for key, ids in (
            ("matches", np.concatenate([given, got])),
            ("likes", browse["shown"][to_me & (browse["liked"] == 1)]),
            ("shown", browse["shown"][to_me]),
        ):
            out[key].append(np.bincount(ids, minlength=n).tolist())
    return out


def export(
    out: Path, cfg: Config, seed: int, rankers: dict[str, type[Ranker]] = RANKERS
) -> dict[str, bool]:
    """Write people.json and one <ranker>.json per finished ranker. Returns name -> available.

    A ranker that isn't in `rankers`, or still raises NotImplementedError, is marked unavailable
    and its old file is removed. Any other error stops the export before anything is written.
    """
    world = build_world(cfg, seed)
    replays = {}
    for name, _, _ in CATALOG:
        if name in rankers:
            try:
                replays[name] = build_replay(world, rankers[name]())
            except NotImplementedError:
                pass
    available = {name: name in replays for name, _, _ in CATALOG}

    people = {
        "n": [cfg.n_a, cfg.n_b],
        "days": cfg.days,
        "seed": seed,
        "traits": list(TRAITS),
        "age_range": list(AGE_RANGE),
        "rankers": [
            {"name": name, "label": label, "blurb": blurb, "available": available[name]}
            for name, label, blurb in CATALOG
        ],
        "sides": {
            s: {
                "appeal": midrank_percentile(getattr(world, s).u).round(4).tolist(),
                "traits": getattr(world, s).traits.round(4).tolist(),
            }
            for s in SIDES
        },
        "join_day": cfg.life.join_day if cfg.life else None,
        "results": {name: results(replay) for name, replay in replays.items()},
    }

    out.mkdir(parents=True, exist_ok=True)
    for name in available:
        path = out / f"{name}.json"
        if name in replays:
            path.write_text(json.dumps(replays[name], separators=(",", ":")))
        else:
            path.unlink(missing_ok=True)
    (out / "people.json").write_text(json.dumps(people, separators=(",", ":")))
    return available

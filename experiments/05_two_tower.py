"""Hinge's two-tower model: is it worth it over matrix factorization, and does it help newcomers?

    uv run python experiments/05_two_tower.py                       # 500 per side, 10 seeds
    uv run python experiments/05_two_tower.py --n 2000 --seeds 3    # final numbers, several minutes

1. Matches made in the live market, beside matrix factorization and versions with parts removed.
2. Newcomers: a fifth of the people are hidden from training. How well can each model rank them, and
   rank others for them? Tried in this world and in one where people's whole type is on their profile.
3. Whether the model with the better offline score makes more matches.

Offline scores are per person: the chance that someone they'd like is ranked above someone they
wouldn't, averaged over people. 0.5 is a coin flip.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rankers.baselines import RandomRanker
from rankers.mf import LikeModel
from rankers.two_tower import Ratings, TwoTowerModel
from sim.config import classroom
from sim.market import simulate
from sim.metrics import summarize
from sim.plots import INK_2, MUTED, RANKER_COLORS, figure, finish
from sim.population import PEOPLE
from sim.preferences import OTHER, SIDES, build_world, visible_fit
from sim.runner import RANKERS

ROOT = Path(__file__).resolve().parent.parent / "results"
# (row label, ranker, settings)
LIVE = [
    ("random", "random", {}),
    ("mf, one-sided", "mf_one_sided", {}),
    ("mf", "mf", {}),
    ("two-tower", "two_tower", {}),
    ("two-tower, shuffled profiles", "two_tower_shuffled", {}),
    ("two-tower, IDs only", "two_tower_ids", {}),
    ("two-tower, profiles only", "two_tower_traits", {}),
    ("two-tower, cross layer", "two_tower", {"tt_cross_layers": 1}),
    ("one_sided_oracle", "one_sided_oracle", {}),
    ("reciprocal_oracle", "reciprocal_oracle", {}),
]
WORLDS = {"calibrated": {}, "whole type on profile": {"visible_share": 1.0}}
NEWCOMERS = 0.2
STEPS, SWEEPS = 500, 60


def live(n: int, seed: int, label: str, name: str, settings: dict) -> dict:
    world = build_world(replace(classroom(n), **settings), seed)
    return {"ranker": label, "seed": seed, **summarize(world, simulate(world, RANKERS[name]()))}


def random_logs(world) -> dict[str, Ratings]:
    """What random's run would leave in the database."""
    log = simulate(world, RandomRanker())
    out = {}
    for i, s in enumerate(SIDES):
        seen, liked, answered, matched = np.zeros((4, world.n(s), world.n(OTHER[s])), bool)
        mine = log.browse["side"] == i
        pair = log.browse["viewer"][mine], log.browse["shown"][mine]
        seen[pair], liked[pair] = True, log.browse["liked"][mine]
        mine = (log.inbox["side"] == 1 - i) & (log.inbox["day_reviewed"] >= 0)
        pair = log.inbox["sender"][mine], log.inbox["recipient"][mine]
        answered[pair], matched[pair] = True, log.inbox["liked_back"][mine]
        out[s] = Ratings(seen, liked, answered, matched)
    return out


def per_person_auc(guess: np.ndarray, likes: np.ndarray, use: np.ndarray) -> float:
    """Average over rows of the chance a yes outranks a no, among the pairs in `use`. Ties = half."""
    found = []
    for g, y, u in zip(guess, likes, use):
        yes, no = g[u & y], np.sort(g[u & ~y])
        if len(yes) and len(no):
            below = np.searchsorted(no, yes, "left") + np.searchsorted(no, yes, "right")
            found.append(below.mean() / (2 * len(no)))
    return float(np.mean(found))


def best_from_profile(world, side: str) -> np.ndarray:
    """The truth, knowing each viewer's type but only the profiles of the people they see."""
    viewers, targets = getattr(world, side), getattr(world, OTHER[side])
    corr = np.array(PEOPLE["sides"][{"a": "women", "b": "men"}[side]]["corr"])
    traits = (targets.traits - targets.traits.mean(axis=0)) / targets.traits.std(axis=0)
    appeal = traits @ np.linalg.solve(corr[1:, 1:], corr[1:, 0])
    kind = visible_fit(viewers, targets)
    kind = (kind - kind.mean(axis=1, keepdims=True)) / kind.std(axis=1, keepdims=True)
    return viewers.w[:, None] * appeal + (1 - viewers.w[:, None]) * (
        np.sqrt(world.cfg.visible_share) * kind
    )


def offline(n: int, seed: int, place: str, model: str) -> list[dict]:
    """Train on random's logs without the newcomers, then test on everyone."""
    world = build_world(replace(classroom(n), **WORLDS[place]), seed)
    cfg, logs, rng = world.cfg, random_logs(world), np.random.default_rng(seed)
    new = {s: rng.random(world.n(s)) < NEWCOMERS for s in SIDES}
    for s, r in logs.items():
        for table in vars(r).values():
            table[new[s]] = False
            table[:, new[OTHER[s]]] = False

    if model == "mf":
        guess = {}
        for s, r in logs.items():
            penalties = cfg.mf_average_penalty, cfg.mf_taste_penalty
            m = LikeModel(r.seen.shape, np.random.default_rng(0), cfg.mf_dims, *penalties)
            m.fit(r.seen, r.liked, SWEEPS)
            guess[s] = m.logits()
    elif model == "best from profile":
        guess = {s: best_from_profile(world, s) for s in SIDES}
    elif model == "truth":
        guess = {"a": world.P, "b": world.Q}
    else:
        traits = {s: getattr(world, s).traits for s in SIDES}
        if model == "two-tower, shuffled profiles":
            traits = {s: rng.permutation(t) for s, t in traits.items()}
        use = {"use_ids": "profiles only" not in model, "use_traits": "IDs only" not in model}
        if model == "two-tower, cross layer":
            cfg = replace(cfg, tt_cross_layers=1)
        m = TwoTowerModel(traits, np.random.default_rng(0), cfg, **use)
        m.fit(logs, STEPS)
        logits = m.all_logits()
        guess = {s: logits[s, False] for s in SIDES}

    rows = []
    for s, likes in (("a", world.DA), ("b", world.DB)):
        me, them, unseen = new[s][:, None], new[OTHER[s]], ~logs[s].seen
        for case, use in (
            ("both known", ~me & ~them & unseen),
            ("ranking newcomers", ~me & them),
            ("ranking for newcomers", me & ~them),
        ):
            score = per_person_auc(guess[s], likes, np.broadcast_to(use, likes.shape))
            row = {"world": place, "model": model, "seed": seed, "side": s, "case": case}
            rows.append({**row, "auc": score})
    return rows


def chart(matches: pd.Series, scores: pd.DataFrame, n: int, seeds: int, path: Path) -> None:
    fig, (left, right) = figure(ncols=2, width=12, height=4.6)
    bars = scores[scores.case == "ranking newcomers"].groupby(["world", "model"]).auc.mean()
    models = [
        ("mf", "Matrix factorization", RANKER_COLORS["mf"]),
        ("two-tower", "Two-tower", RANKER_COLORS["two_tower"]),
        ("best from profile", "Best possible from profiles", MUTED),
    ]
    for i, (model, label, color) in enumerate(models):
        x = np.arange(len(WORLDS)) + (i - 1) * 0.27
        heights = [bars[place, model] for place in WORLDS]
        left.bar(x, np.array(heights) - 0.5, 0.25, bottom=0.5, color=color, label=label)
        for at, h in zip(x, heights):
            left.annotate(f"{h:.2f}", (at, h), (0, 3), textcoords="offset points", ha="center")
    left.set_xticks(
        range(len(WORLDS)), ["Our world\n(profiles say little)", "Whole type\non profile"]
    )
    left.grid(axis="x", visible=False)
    left.set(ylim=(0.48, 0.85), ylabel="Chance of ranking a like above a pass")
    left.set_title("Ranking people with no history")

    offline_score = scores[(scores.world == "calibrated") & (scores.case == "both known")]
    offline_score = offline_score.groupby("model").auc.mean()
    names = matches.drop(["one_sided_oracle", "reciprocal_oracle"]).sort_values().index
    for y, name in enumerate(names):
        color = RANKER_COLORS["two_tower" if name.startswith("two-tower") else "mf"]
        color = RANKER_COLORS["random"] if name == "random" else color
        right.barh(y, matches[name], 0.7, color=color)
        text = f"{matches[name]:,.0f}"
        if name in offline_score.index:
            text += f"  (offline {offline_score[name]:.2f})"
        right.annotate(
            text, (matches[name], y), (4, 0), textcoords="offset points", va="center", color=INK_2
        )
    labels = [n.replace("mf", "matrix factorization") for n in names]
    right.set_yticks(range(len(names)), [n[0].upper() + n[1:] for n in labels])
    right.grid(axis="y", visible=False)
    right.set(xlabel="Matches made live", xlim=(0, 1.35 * matches[names].max()))
    right.xaxis.set_major_locator(plt.MaxNLocator(4))
    right.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    right.set_title("Same offline score, different matches")
    for ax in (left, right):
        ax.title.set_color(INK_2)
    finish(
        fig,
        path,
        "Two-tower vs. matrix factorization",
        f"{n:,} per side on average · mean of {seeds} seeds",
        legend_ax=left,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="average people per side")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    start = time.perf_counter()
    learned = [label for label, name, _ in LIVE if label == "mf" or name.startswith("two_tower")]
    tests = [("calibrated", m) for m in [*learned, "best from profile", "truth"]]
    tests += [("whole type on profile", m) for m in ("mf", "two-tower", "best from profile")]
    with ProcessPoolExecutor(args.workers) as pool:
        seeds = range(args.seeds)
        runs = [pool.submit(live, args.n, seed, *row) for row in LIVE for seed in seeds]
        checks = [pool.submit(offline, args.n, seed, *test) for test in tests for seed in seeds]
        totals = pd.DataFrame([r.result() for r in runs])
        scores = pd.DataFrame([row for c in checks for row in c.result()])

    out = ROOT / f"n{args.n}"
    out.mkdir(parents=True, exist_ok=True)
    totals.to_csv(out / "05_two_tower_matches.csv", index=False)
    scores.to_csv(out / "05_two_tower_offline.csv", index=False)

    by_seed = totals.pivot(index="seed", columns="ranker", values="matches")
    table = totals.groupby("ranker")[["matches", "dead_like_share", "zero_match_pct"]].mean()
    table["vs random"] = by_seed.div(by_seed["random"], axis=0).mean()
    against_mf = by_seed.div(by_seed["mf"], axis=0)
    table["vs mf"] = against_mf.mean()
    table["± (seeds)"] = against_mf.std() / args.seeds**0.5
    chart(table["matches"], scores, args.n, args.seeds, out / "05_two_tower.png")
    print(table.sort_values("matches").round(3).to_string())
    print("\nOffline scores, trained on random's logs without the newcomers:")
    wide = scores.pivot_table(index=["world", "model"], columns=["case", "side"], values="auc")
    print(wide.round(3).to_string())
    print(f"{time.perf_counter() - start:.0f}s -> results/n{args.n}/05_two_tower.png")


if __name__ == "__main__":
    main()

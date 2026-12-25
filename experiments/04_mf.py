"""Matrix factorization: does learning from likes find hidden taste, and what is that worth?

    uv run python experiments/04_mf.py                       # 500 per side, 10 seeds
    uv run python experiments/04_mf.py --n 2000 --seeds 3    # final numbers, a few minutes

1. Matches made in the live market, where the model starts with nothing and learns every night.
2. How well it recovers true preferences from random's logs, on pairs nobody has seen.
3. Whether its guesses about the people it shows are honest.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from rankers.baselines import RandomRanker
from rankers.mf import MFRanker
from sim.calibration import auc, pair_part
from sim.config import classroom
from sim.market import simulate
from sim.metrics import summarize
from sim.plots import INK_2, figure, finish, series_lines
from sim.preferences import SIDES, build_world, hidden_fit
from sim.runner import RANKERS

ROOT = Path(__file__).resolve().parent.parent / "results"
# (row label, ranker, settings)
LIVE = [
    ("random", "random", {}),
    ("recon", "recon", {}),
    ("mf, popularity only", "mf", {"mf_dims": 0}),
    ("mf, shuffled taste", "mf_shuffled", {}),
    ("mf, one-sided", "mf_one_sided", {}),
    ("mf", "mf", {}),
    ("one_sided_oracle", "one_sided_oracle", {}),
    ("reciprocal_oracle", "reciprocal_oracle", {}),
]


def live(n: int, seed: int, label: str, name: str, settings: dict) -> tuple[dict, list[dict]]:
    """One run: totals, and matches per day."""
    world = build_world(replace(classroom(n), **settings), seed)
    ranker, guesses = RANKERS[name](), []
    if label == "mf":
        scores = ranker.scores

        def remember(side, state):
            score = scores(side, state)
            # Hand back the original: rounding it would erase the noise that breaks ties.
            guesses.append(score.astype(np.float32))
            return score

        ranker.scores = remember
    res = simulate(world, ranker)
    row = {"ranker": label, "seed": seed, "hidden fit": hidden_fit_shown(world, res)}
    if label == "mf":
        row |= guess_vs_truth(world, res, guesses)
    match_days = res.inbox["day_reviewed"][res.inbox["liked_back"].astype(bool)]
    per_day = np.bincount(match_days, minlength=res.days + 1)
    daily = [
        {"ranker": label, "seed": seed, "day": day + 1, "matches": m}
        for day, m in enumerate(per_day)
    ]
    return row | summarize(world, res), daily


def hidden_fit_shown(world, res) -> float:
    """How well the people shown in the second half suit the viewer's hidden taste: 0.5 is no
    better than chance, 1 is the best fit there is."""
    b, late = res.browse, res.browse["day"] >= res.days // 2
    found = []
    for i, (v, t) in enumerate(((world.a, world.b), (world.b, world.a))):
        fit = hidden_fit(v, t)
        rank = (np.argsort(np.argsort(fit, axis=1), axis=1) + 0.5) / fit.shape[1]
        rows = late & (b["side"] == i)
        found.append(rank[b["viewer"][rows], b["shown"][rows]])
    return float(np.concatenate(found).mean())


def guess_vs_truth(world, res, guesses) -> dict:
    """For everyone the model showed in the second half: its guess at a match, and the truth."""
    b = res.browse
    guess, truth = [], []
    for i, true in enumerate((world.P * world.Q_back.T, world.Q * world.P_back.T)):
        for day in range(res.days // 2, res.days):
            rows = (b["side"] == i) & (b["day"] == day)
            pair = b["viewer"][rows], b["shown"][rows]
            guess.append(guesses[2 * day + i][pair])
            truth.append(true[pair])
    return {"guess": np.concatenate(guess).mean(), "truth": np.concatenate(truth).mean()}


def recovery(n: int, seed: int) -> list[dict]:
    """Learn from random's logs, day by day, and test on pairs that log never touches."""
    world = build_world(classroom(n), seed)
    log = simulate(world, RandomRanker())
    ranker = MFRanker()
    ranker.reset(world, np.random.default_rng(0))
    seen = {s: np.zeros_like(ranker.seen[s]) for s in SIDES}
    for i, s in enumerate(SIDES):
        mine = log.browse["side"] == i
        seen[s][log.browse["viewer"][mine], log.browse["shown"][mine]] = True
    rows, every = [], max(1, log.days // 11)
    for day in range(log.days):
        for i, (s, chance, likes) in enumerate(
            (("a", world.P, world.DA), ("b", world.Q, world.DB))
        ):
            today = (log.browse["side"] == i) & (log.browse["day"] <= day)
            pair = log.browse["viewer"][today], log.browse["shown"][today]
            ranker.seen[s][pair], ranker.liked[s][pair] = True, log.browse["liked"][today]
            ranker.models[s].fit(ranker.seen[s], ranker.liked[s], world.cfg.mf_sweeps)
            if (day + 1) % every:
                continue  # scoring millions of pairs is the slow part, so do it about 11 times
            guess, new = ranker.models[s].logits(), ~seen[s]
            truth = np.log(chance / (1 - chance))
            rows.append(
                {
                    "seed": world.seed,
                    "side": s,
                    "day": day + 1,
                    "auc": auc(guess[new], likes[new]),
                    "best_auc": auc(truth[new], likes[new]),
                    "corr": np.corrcoef(guess[new], truth[new])[0, 1],
                    "taste": np.corrcoef(pair_part(guess)[new], pair_part(truth)[new])[0, 1],
                    "popularity": np.corrcoef(guess.mean(axis=0), truth.mean(axis=0))[0, 1],
                }
            )
    return rows


def chart(daily: pd.DataFrame, learned: pd.DataFrame, n: int, seeds: int, path: Path) -> None:
    fig, (left, right) = figure(ncols=2, width=10.5, height=4.6)
    shown = daily[~daily.ranker.str.startswith("mf,")]
    series_lines(left, shown, "day", "matches")
    left.set(xlabel="Day", ylabel="Matches made that day", title="Live: it starts knowing nothing")
    left.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    both = learned.groupby(["seed", "day"])[["popularity", "taste"]].mean().reset_index()
    for column, label, style, dy in (
        ("popularity", "who is popular", "-", -16),
        ("taste", "who suits whom", "--", 8),
    ):
        g = both.groupby("day")[column].mean()
        right.plot(g.index, g, color="#4a3aa7", linewidth=2, linestyle=style)
        right.annotate(
            label,
            (g.index[-1], g.iloc[-1]),
            (0, dy),
            textcoords="offset points",
            ha="right",
            color=INK_2,
        )
    right.set(
        xlabel="Days of random's logs learned from",
        ylabel="Correlation with the truth",
        title="Popularity comes quickly, taste slowly",
        ylim=(0, 1.08),
    )
    for ax in (left, right):
        ax.title.set_color(INK_2)
    finish(
        fig,
        path,
        "Matrix factorization catches up with the oracles as it learns",
        f"{n:,} per side on average · mean of {seeds} seeds, band = min–max",
        legend_ax=left,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500, help="average people per side")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        seeds = range(args.seeds)
        runs = [pool.submit(live, args.n, seed, *row) for seed in seeds for row in LIVE]
        logs = [pool.submit(recovery, args.n, seed) for seed in seeds]
        done = [r.result() for r in runs]
        learned = pd.DataFrame([row for r in logs for row in r.result()])
    totals = pd.DataFrame([d[0] for d in done])
    daily = pd.DataFrame([row for d in done for row in d[1]])
    honesty = totals[totals.ranker == "mf"][["guess", "truth"]].mean()

    out = ROOT / f"n{args.n}"
    out.mkdir(parents=True, exist_ok=True)
    totals.to_csv(out / "04_mf_matches.csv", index=False)
    daily.to_csv(out / "04_mf_daily.csv", index=False)
    learned.to_csv(out / "04_mf_recovery.csv", index=False)
    chart(daily, learned, args.n, args.seeds, out / "04_mf.png")

    columns = ["matches", "hidden fit", "dead_like_share", "a_zero_match_pct", "b_zero_match_pct"]
    table = totals.groupby("ranker")[columns].mean()
    by_seed = totals.pivot(index="seed", columns="ranker", values="matches")
    table["vs random"] = by_seed.div(by_seed["random"], axis=0).mean()
    floor, best = by_seed["random"], by_seed["reciprocal_oracle"]
    table["gap closed"] = by_seed.sub(floor, axis=0).div(best - floor, axis=0).mean()
    print(table.sort_values("matches").round(2).to_string())
    last = learned[learned.day == learned.day.max()]
    print("\nLearned from all of random's logs, tested on pairs nobody has seen:")
    print(last.groupby("side").mean().drop(columns=["seed", "day"]).round(3).to_string())
    print(f"\nPeople it showed: guessed {honesty.guess:.1%} match, really {honesty.truth:.1%}")
    print(f"{time.perf_counter() - start:.0f}s -> results/n{args.n}/04_mf.png")


if __name__ == "__main__":
    main()

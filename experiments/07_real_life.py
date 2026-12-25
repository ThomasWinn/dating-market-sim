"""What changes once people join late, matches go somewhere or go quiet, and people leave?

    uv run python experiments/07_real_life.py --n 500 --seeds 10

Three versions of the same market, on the same people:

    basic       everyone is there every day and nothing happens after a match
    newcomers   only the late joiners, so their numbers aren't mixed up with people leaving
    real life   everything in sim/life.py
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from sim.config import LifeConfig, classroom
from sim.runner import run_grid

RESULTS = Path(__file__).resolve().parent.parent / "results"
RANKERS = [
    "random",
    "popularity",
    "elo",
    "recon",
    "mf",
    "two_tower",
    "one_sided_oracle",
    "reciprocal_oracle",
]
VERSIONS = {
    "basic": None,
    "newcomers": LifeConfig(talk_rate=0.0, patience=None),
    "real life": LifeConfig(),
}
KEEP = [
    "version",
    "seed",
    "ranker",
    "matches",
    "zero_match_pct",
    "chats",
    "couples",
    "a_quit_pct",
    "b_quit_pct",
    "newcomer_first_day",
    "newcomer_matches",
    "regular_matches",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    base = classroom(args.n)
    jobs = [({"version": name}, replace(base, life=life)) for name, life in VERSIONS.items()]
    df = run_grid(jobs, range(args.seeds), RANKERS, args.workers)[KEEP]
    out = RESULTS / f"n{args.n}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "07_real_life.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    for name in VERSIONS:
        rows = df[df.version == name].drop(columns=["version", "seed"]).dropna(axis=1, how="all")
        g = rows.groupby("ranker").mean().reindex(RANKERS)
        if name != "basic":
            g["newcomers vs others"] = g.newcomer_matches / g.regular_matches
        if name == "real life":
            g["talk %"] = 100 * g.chats / g.matches
        print(f"\n{name}\n{g.round(2).to_string()}")

    print("\nTwo-tower minus matrix factorization, same people (mean ± standard error):")
    new = df[df.version == "newcomers"]
    for metric in ("matches", "newcomer_first_day", "newcomer_matches"):
        wide = new.pivot(index="seed", columns="ranker", values=metric)
        gap = wide.two_tower - wide.mf
        se = gap.std() / len(gap) ** 0.5
        share = 100 * gap.mean() / wide.mf.mean()
        print(f"  {metric:<20} {gap.mean():+.2f} ± {se:.2f}   ({share:+.0f}%)")


if __name__ == "__main__":
    main()

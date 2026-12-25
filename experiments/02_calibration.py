"""Do simulated likes behave like real ones? Prints each target beside the simulator's value.

    uv run python experiments/02_calibration.py

The real numbers are recomputed if the raw data is on this machine (neither dataset is in the repo):

- data/speed_dating/speed_dating.csv: see experiments/fit_people.py
- data/libimseti/{ratings,gender}.dat: Brozovsky & Petricek 2007. 17 million 1-10 ratings from a
  Czech dating site. A rating above the rater's own average counts as a yes.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rankers.baselines import RandomRanker
from sim.calibration import agreement, held_out_shares, mutual, pair_part
from sim.config import Config
from sim.market import simulate
from sim.metrics import summarize
from sim.preferences import build_world, visible_fit

DATA = Path(__file__).resolve().parent.parent / "data"
SIZE = 3000  # Libimseti's most active raters x most rated profiles
SEEN = 0.073  # share of those pairs with a rating, men rating women


def speed_dating() -> dict[str, float] | None:
    path = DATA / "speed_dating/speed_dating.csv"
    if not path.exists():
        return None
    dates = pd.read_csv(path, encoding="latin1").dropna(subset=["pid", "dec", "dec_o"])
    men = dates[dates.gender == 1]
    rows = []
    for _, event in men.groupby("wave"):
        a = event.pivot(index="iid", columns="pid", values="dec")
        b = event.pivot(index="iid", columns="pid", values="dec_o")
        everyone_met = a.notna().all(axis=1)
        a, b = a[everyone_met].to_numpy(), b[everyone_met].to_numpy()
        if min(a.shape) >= 6:
            both = (agreement(a) + agreement(b.T)) / 2
            rows.append((both, mutual(a, b.T), a.size))
    agree, both_ways, size = np.array(rows).T
    return {
        "agreement": np.average(agree, weights=size),
        "mutual": np.average(both_ways, weights=size),
    }


def libimseti() -> dict[str, float] | None:
    folder = DATA / "libimseti"
    if not (folder / "ratings.dat").exists():
        return None
    names = ["rater", "rated", "rating"]
    ratings = pd.read_csv(folder / "ratings.dat", header=None, names=names, dtype=np.int32)
    gender = pd.read_csv(folder / "gender.dat", header=None, index_col=0)[1]
    rater, rated = (gender.reindex(ratings[c]).to_numpy() for c in ("rater", "rated"))
    found = []
    for one, other in (("M", "F"), ("F", "M")):
        x = ratings[(rater == one) & (rated == other)]
        for column in ("rater", "rated"):
            x = x.assign(
                **{
                    f"keep_{column}": x[column].map(
                        x[column].value_counts().rank(ascending=False, method="first")
                    )
                    <= SIZE
                }
            )
        x = x[x.keep_rater & x.keep_rated]
        rows, cols = pd.factorize(x.rater)[0], pd.factorize(x.rated)[0]
        yes = (x.rating > x.groupby("rater").rating.transform("mean")).to_numpy()
        found.append(held_out_shares(rows, cols, yes, (rows.max() + 1, cols.max() + 1)))
    agree, learnable = np.mean(found, axis=0)
    return {"agreement": agree, "learnable": learnable}


def simulated() -> dict[str, float]:
    world = build_world(Config(n_a=SIZE, n_b=SIZE), seed=0)
    rows, cols = np.nonzero(np.random.default_rng(0).random((SIZE, SIZE)) < SEEN)
    agree, visible, learnable = [], [], []
    for likes, v, t in ((world.DA, world.a, world.b), (world.DB, world.b, world.a)):
        agree.append(agreement(likes))
        fit = pair_part(visible_fit(v, t)).ravel()
        visible.append(np.corrcoef(pair_part(likes).ravel(), fit)[0, 1] ** 2)
        learnable.append(held_out_shares(rows, cols, likes[rows, cols], (SIZE, SIZE))[1])
    return {
        "agreement": np.mean(agree),
        "visible": np.mean(visible),
        "learnable": np.mean(learnable),
        "mutual": mutual(world.DA, world.DB),
    }


def accepted() -> dict[str, float]:
    worlds = (build_world(Config(), seed) for seed in range(5))
    rows = pd.DataFrame([summarize(w, simulate(w, RandomRanker())) for w in worlds]).mean()
    return {"men accept": rows.a_accept_rate, "women accept": rows.b_accept_rate}


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(f) for f in (speed_dating, libimseti, simulated, accepted)]
        dating, ratings, likes, accepts = (j.result() for j in jobs)
    sim = likes | accepts
    targets = [
        ("agreement", 0.30, "agreement on who is liked"),
        ("visible", 0.01, "pair-specific choice explained by visible traits"),
        ("learnable", 0.07, "pair-specific choice a matrix factorization learns"),
        ("mutual", 0.07, "mutual liking beyond popularity"),
        ("men accept", 0.406, "likes men accept"),
        ("women accept", 0.092, "likes women accept"),
    ]
    print(f"{'':<52}{'target':>8}{'simulator':>11}{'speed dating':>14}{'Libimseti':>11}")
    for key, target, label in targets:
        real = [f"{d[key]:.3f}" if d and key in d else "-" for d in (dating, ratings)]
        print(f"{label:<52}{target:>8.3f}{sim[key]:>11.3f}{real[0]:>14}{real[1]:>11}")


if __name__ == "__main__":
    main()

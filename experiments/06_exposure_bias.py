"""What a model learns depends on who the old ranker chose to show.

    uv run python experiments/06_exposure_bias.py

The same model is trained on browse logs from different rankers, on the same people. Each is tested
two ways:

- own log:   on 15% of that log, held out. This is all a company usually has.
- everyone:  on every pair the log doesn't contain. Only a simulator can check this.

"says" and "really" compare its average guess with the truth on those unseen pairs.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rankers.mf import LikeModel
from sim.calibration import auc
from sim.config import classroom
from sim.market import simulate
from sim.preferences import build_world
from sim.runner import RANKERS

ROOT = Path(__file__).resolve().parent.parent / "results"
LOGS = ["random", "elo", "popularity", "mf"]
SWEEPS = 60


def train(world, seen, liked) -> np.ndarray:
    cfg = world.cfg
    penalties = cfg.mf_average_penalty, cfg.mf_taste_penalty
    model = LikeModel(seen.shape, np.random.default_rng(0), cfg.mf_dims, *penalties)
    model.fit(seen, liked, SWEEPS)
    return model.logits()


def job(seed: int) -> list[dict]:
    world = build_world(classroom(500), seed)
    rows = []
    for name in LOGS:
        browse = simulate(world, RANKERS[name]()).browse
        for side, truth, likes in ((0, world.P, world.DA), (1, world.Q, world.DB)):
            mine = browse["side"] == side
            v, s = browse["viewer"][mine], browse["shown"][mine]
            held_out = np.random.default_rng(seed).random(len(v)) < 0.15
            seen = np.zeros(truth.shape, bool)
            seen[v[~held_out], s[~held_out]] = True
            guess = train(world, seen, likes & seen)
            new = ~seen
            new[v, s] = False
            rows.append(
                {
                    "log": name,
                    "seed": seed,
                    "side": "men" if side == 0 else "women",
                    "own log": auc(guess[v, s][held_out], likes[v, s][held_out]),
                    "everyone": auc(guess[new], likes[new]),
                    "says": (1 / (1 + np.exp(-guess[new]))).mean(),
                    "really": truth[new].mean(),
                    "shown under 10 times": float(
                        np.mean(np.bincount(s, minlength=truth.shape[1]) < 10)
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.DataFrame([row for rows in pool.map(job, range(args.seeds)) for row in rows])
    out = ROOT / "n500"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "06_exposure_bias.csv", index=False)
    table = df.groupby(["side", "log"], sort=False).mean().drop(columns="seed")
    print(table.sort_index(level="side", sort_remaining=False).round(3).to_string())


if __name__ == "__main__":
    main()

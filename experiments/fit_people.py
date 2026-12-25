"""Summarize the real people behind the simulated ones: averages, spreads and correlations.

    uv run python experiments/fit_people.py        # writes sim/people.json

Input is the Columbia speed dating data (Fisman et al. 2006): 551 students, 2002-2004. It isn't in
the repo. Download it to data/speed_dating/speed_dating.csv from
https://sites.stat.columbia.edu/gelman/arm/examples/speed.dating/

Only summary numbers are written, never anyone's answers. Every trait is scaled to [0, 1] first.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sim.config import AGE_RANGE, TRAITS

ROOT = Path(__file__).resolve().parent.parent
GENDER = {"men": 1, "women": 0}
# goal: 1 fun night out, 2 meet new people, 3 get a date, 4 serious relationship, 5 to say I did it
SERIOUS = {1: 0.0, 5: 0.0, 2: 1 / 3, 3: 2 / 3, 4: 1.0}
# The goal was for one event, where 4% wanted something serious, so its average and spread say
# nothing about an app. These two are our guess. Its correlations still come from the data.
SERIOUS_GUESS = (0.5, 0.3)


def ten(x: pd.Series) -> pd.Series:
    """A 1-10 answer as [0, 1]. A few people answered 0 or above 10."""
    return ((x - 1) / 9).clip(0, 1)


def scaled_traits(p: pd.DataFrame) -> pd.DataFrame:
    lo, hi = AGE_RANGE
    return pd.DataFrame(
        {
            "age": ((p.age - lo) / (hi - lo)).clip(0, 1),
            "serious": p.goal.map(SERIOUS),
            "religion": ten(p.imprelig),
            "going out": (7 - p.go_out) / 6,  # 1 = several times a week, 7 = almost never
            "ambition": ten(p.amb3_1),
            "exercise": ten(p.exercise),
            "hiking": ten(p.hiking),
            "arts": ten(p[["museums", "art", "theater"]].mean(axis=1)),
            "music": ten(p.music),
            "gaming": ten(p.gaming),
            "reading": ten(p.reading),
            "nightlife": ten(p.clubbing),
        }
    )[list(TRAITS)]


def nearest_correlation(c: np.ndarray) -> np.ndarray:
    """Pairwise correlations with missing answers may not fit together; nudge them so they do."""
    values, vectors = np.linalg.eigh(c)
    fixed = vectors @ np.diag(np.maximum(values, 1e-6)) @ vectors.T
    scale = np.sqrt(np.diag(fixed))
    return fixed / np.outer(scale, scale)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=ROOT / "data/speed_dating/speed_dating.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "sim/people.json")
    args = ap.parse_args()

    dates = pd.read_csv(args.csv, encoding="latin1")
    people = dates.drop_duplicates("iid").set_index("iid")
    traits = scaled_traits(people)
    # Appeal: the share of dates who said yes to this person, against others at the same event.
    liked = dates.groupby("pid").dec.mean().reindex(people.index)
    appeal = liked - liked.groupby([people.wave, people.gender]).transform("mean")

    within = traits - traits.groupby(people.gender).transform("mean")
    between_traits = within.corr().to_numpy()
    out = {"traits": list(TRAITS), "sides": {}}
    for side, code in GENDER.items():
        mine = people.gender == code
        mean, sd = traits[mine].mean(), traits[mine].std()
        mean["serious"], sd["serious"] = SERIOUS_GUESS
        with_appeal = traits[mine].corrwith(appeal[mine]).to_numpy()
        corr = np.block(
            [[np.ones((1, 1)), with_appeal[None]], [with_appeal[:, None], between_traits]]
        )
        out["sides"][side] = {
            "mean": mean.round(3).tolist(),
            "sd": sd.round(3).tolist(),
            "corr": nearest_correlation(corr).round(3).tolist(),  # row and column 0 are appeal
        }
        print(
            side,
            pd.DataFrame({"mean": mean, "sd": sd, "with appeal": with_appeal}).round(2),
            sep="\n",
        )
    args.out.write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

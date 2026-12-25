"""Export runs for the browser viewer: the basic market, and the same one with real life on.

uv run python experiments/export_replay.py
python3 -m http.server --directory viewer 8000     # then open http://localhost:8000
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from sim.config import LifeConfig, classroom
from sim.replay import export

DATA = Path(__file__).resolve().parent.parent / "viewer" / "data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=500, help="average people per side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DATA)
    args = ap.parse_args()

    basic = classroom(args.n)
    versions = [("basic", basic, args.out)]
    versions.append(("real life", replace(basic, life=LifeConfig()), args.out / "life"))
    with ProcessPoolExecutor(len(versions)) as pool:
        runs = [pool.submit(export, out, cfg, args.seed) for _, cfg, out in versions]
        done = [run.result() for run in runs]
    for (version, _, out), available in zip(versions, done):
        print(version)
        for name, ok in available.items():
            if ok:
                path = out / f"{name}.json"
                matches = json.loads(path.read_text())["summary"]["matches"]
                print(f"  {name:<18} {matches:>6,} matches   {path.stat().st_size / 1e6:.1f} MB")
            else:
                print(f"  {name:<18} not implemented yet")


if __name__ == "__main__":
    main()

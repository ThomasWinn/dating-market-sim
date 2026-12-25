"""Export runs for the browser viewer.

uv run python experiments/export_replay.py
python3 -m http.server --directory viewer 8000     # then open http://localhost:8000
"""

import argparse
import json
from pathlib import Path

from sim.config import classroom
from sim.replay import export

DATA = Path(__file__).resolve().parent.parent / "viewer" / "data"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=500, help="average people per side")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DATA)
    args = ap.parse_args()

    for name, available in export(args.out, classroom(args.n), args.seed).items():
        if available:
            path = args.out / f"{name}.json"
            matches = json.loads(path.read_text())["summary"]["matches"]
            size = path.stat().st_size / 1e6
            print(f"{name:<18} {matches:>6,} matches   {size:.1f} MB")
        else:
            print(f"{name:<18} not implemented yet")


if __name__ == "__main__":
    main()

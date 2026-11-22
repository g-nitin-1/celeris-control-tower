#!/usr/bin/env python3
"""Rolling-origin backtests for the Celeris demand forecast.

    python3 run_backtest.py                  # official windows and personal splits
    python3 run_backtest.py --set official   # windows shown in the dashboard -> outputs/backtest/
    python3 run_backtest.py --set personal   # internal 75/19 and 78/16 splits -> outputs/personal_backtest/
    python3 run_backtest.py --no-gbm         # classical methods only (seconds)

Requires pandas, NumPy and LightGBM.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from celeris import backtest, data  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("all", "official", "personal"), default="all")
    parser.add_argument("--no-gbm", action="store_true", help="skip LightGBM and the blend")
    parser.add_argument("--jobs", type=int, default=0, help="parallel windows (default: one per window)")
    parser.add_argument("--data", type=Path, help="folder with the extracted CSVs")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    start = time.time()
    data_dir = args.data or data.find_data_dir(ROOT)
    panel = data.build_panel(data_dir)
    print(f"Cleaned panel: {len(panel):,} SKU-region-months, {panel.demand.notna().sum():,} with known demand "
          f"({time.time() - start:.0f}s)")
    kinds = ("official", "personal") if args.set == "all" else (args.set,)
    backtest.run_sets(kinds, panel, data_dir, args.out, use_gbm=not args.no_gbm, jobs=args.jobs)


if __name__ == "__main__":
    main()

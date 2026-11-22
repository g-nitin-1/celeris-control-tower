#!/usr/bin/env python3
"""Build the submission file: a forecast for every test.csv row (Nov 2026 - May 2028).

    python3 run_forecast.py --label v1   # writes outputs/forecast/submission.csv and labelled copies
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from celeris import data, forecast  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True, help="version label for the saved copies, e.g. v1")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "forecast")
    args = parser.parse_args()
    start = time.time()
    data_dir = data.find_data_dir(ROOT)
    panel = data.build_panel(data_dir)
    out, notes = forecast.build(panel, data_dir)
    sub = forecast.write(out, notes, panel, data_dir, args.out, args.label)
    print(f"Wrote {args.out / 'submission.csv'}: {len(sub):,} rows, checks passed ({time.time() - start:.0f}s)")
    print(out.rule.str.replace(r" \(.*?\)| x[0-9.]+", "", regex=True).value_counts().to_string())


if __name__ == "__main__":
    main()

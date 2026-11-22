#!/usr/bin/env python3
"""Clean the macro indicators and screen which one leads each product family.

    python3 run_macro_screen.py   # writes outputs/analysis/
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from celeris import data, macro  # noqa: E402


def main():
    out = ROOT / "outputs" / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    data_dir = data.find_data_dir(ROOT)
    panel = data.build_panel(data_dir)
    indicators, fixes = macro.clean_macro(data_dir)
    indicators.reset_index().assign(Date=lambda d: d.Date.astype(str)).to_csv(out / "macro_indicators_clean.csv", index=False)
    pd.DataFrame(fixes).to_csv(out / "macro_fixes.csv", index=False)
    grid = macro.lead_lag(panel, indicators)
    grid.to_csv(out / "macro_lead_lag.csv", index=False)
    best = macro.best_leads(grid)
    best.to_csv(out / "macro_best_leads.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(fixes).to_string(index=False))
    print(best.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

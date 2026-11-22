#!/usr/bin/env python3
"""The whole pipeline in one command: clean the raw CSVs, write the anomaly register and the
data-quality report, screen the macro indicators, backtest, forecast and write every table the
dashboard reads.

    python3 run_pipeline.py --label v5_2026-11-23            # everything (about 10 minutes)
    python3 run_pipeline.py --skip-backtest --skip-forecast   # data tables only, reusing the latest forecast

Outputs: outputs/pipeline/ (dashboard tables), outputs/analysis/ (macro), outputs/backtest/
(official backtest) and outputs/forecast/ (submission.csv and labelled copies). The internal
personal backtest is separate: python3 run_backtest.py --set personal.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from celeris import anomalies, backtest, data, export, forecast, macro, profiles, quality  # noqa: E402


def latest_forecast(out_dir):
    files = sorted(Path(out_dir).glob("forecast_detail_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None, None
    return pd.read_csv(files[-1]), files[-1].name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", help="version label for the forecast files, e.g. v5_2026-11-23")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-forecast", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    if not args.skip_forecast and not args.label:
        parser.error("--label is required unless --skip-forecast is given")
    start = time.time()
    say = lambda msg: print(f"[{time.time() - start:5.0f}s] {msg}", flush=True)
    data_dir = data.find_data_dir(ROOT)
    pipe = args.out / "pipeline"
    pipe.mkdir(parents=True, exist_ok=True)

    panel = data.build_panel(data_dir)
    say(f"cleaned panel: {len(panel):,} SKU-region-months, {panel.demand.notna().sum():,} with known demand")
    master = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    events = pd.read_csv(data_dir / "events_calendar.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)

    indicators, fixes = macro.clean_macro(data_dir)
    ana = args.out / "analysis"
    ana.mkdir(parents=True, exist_ok=True)
    indicators.reset_index().assign(Date=lambda d: d.Date.astype(str)).to_csv(ana / "macro_indicators_clean.csv", index=False)
    pd.DataFrame(fixes).to_csv(ana / "macro_fixes.csv", index=False)
    grid = macro.lead_lag(panel, indicators)
    grid.to_csv(ana / "macro_lead_lag.csv", index=False)
    macro.best_leads(grid).to_csv(ana / "macro_best_leads.csv", index=False)
    say("macro indicators cleaned and screened -> outputs/analysis/")

    rep, issues = quality.report(data_dir, panel, fixes)
    (pipe / "data_quality_report.json").write_text(json.dumps(rep, indent=2, default=int))
    issues.to_csv(pipe / "data_quality_issues.csv", index=False)
    say(f"data-quality report: {len(issues)} checks -> outputs/pipeline/data_quality_report.json")

    if not args.skip_backtest:
        say("official backtest (3 windows, in parallel)...")
        backtest.run_sets(("official",), panel, data_dir, args.out, log=say)

    if not args.skip_forecast:
        say("forecast...")
        out, notes = forecast.build(panel, data_dir)
        forecast.write(out, notes, panel, data_dir, args.out / "forecast", args.label)
        say(f"forecast {args.label}: outputs/forecast/submission.csv (checks passed)")
    detail, name = latest_forecast(args.out / "forecast")

    if detail is not None:
        export.forecast_table(detail, panel, master).to_csv(pipe / "forecast_dashboard.csv", index=False)
        say(f"forecast table from {name} -> outputs/pipeline/forecast_dashboard.csv")
    reg = anomalies.build(panel, master, events, detail)
    reg.to_csv(pipe / "anomaly_register.csv", index=False)
    say(f"anomaly register: {len(reg):,} entries -> outputs/pipeline/anomaly_register.csv")
    profiles.build(panel, master, test, detail).to_csv(pipe / "series_profile.csv", index=False)
    hist = export.history(panel)
    hist.to_csv(pipe / "history_clean.csv.gz", index=False)
    say(f"clean history: {len(hist):,} rows ({(hist.record_status == 'no record').sum():,} months with no record)")
    export.stockouts(data_dir, panel).to_csv(pipe / "stockouts_clean.csv", index=False)
    export.master_clean(data_dir, panel).to_csv(pipe / "sku_master_clean.csv", index=False)
    say("done")


if __name__ == "__main__":
    main()

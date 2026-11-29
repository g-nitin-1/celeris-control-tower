"""Checks on the cleaning rules, the forecast file and the pipeline tables.

    python3 -m pytest -q
"""
from pathlib import Path

import pandas as pd
import pytest

from celeris import anomalies, data, forecast, macro

ROOT = Path(__file__).resolve().parents[1]
FORECASTS = ROOT / "outputs" / "forecast"


@pytest.fixture(scope="session")
def data_dir():
    try:
        return data.find_data_dir(ROOT)
    except FileNotFoundError:
        pytest.skip("official data not found: extract student_data (6)ee1afb6.zip here (see README)")


@pytest.fixture(scope="session")
def panel(data_dir):
    return data.build_panel(data_dir)


@pytest.fixture(scope="session")
def master(data_dir):
    return pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")


def latest_detail():
    files = sorted(FORECASTS.glob("forecast_detail_*.csv"), key=lambda p: p.stat().st_mtime)
    if not files:
        pytest.skip("no forecast built yet")
    return pd.read_csv(files[-1])


def test_data_folder_from_a_plain_unzip_or_one_level_down(tmp_path):
    flat, nested = tmp_path / "flat", tmp_path / "nested"
    (flat / "student_data").mkdir(parents=True)
    (flat / "student_data" / "train.csv").write_text("x")
    (nested / "student_data (6)ee1afb6" / "student_data").mkdir(parents=True)
    (nested / "student_data (6)ee1afb6" / "student_data" / "train.csv").write_text("x")
    assert data.find_data_dir(flat) == flat / "student_data"
    assert data.find_data_dir(nested) == nested / "student_data (6)ee1afb6" / "student_data"
    with pytest.raises(FileNotFoundError):
        data.find_data_dir(tmp_path / "missing")


def test_one_row_per_month_sku_region(panel):
    assert not panel.duplicated(["month", "sku", "region"]).any()


def test_months_and_labels_are_clean(panel):
    assert panel.month.min() == data.FIRST and panel.month.max() == data.LAST
    assert set(panel.region) == set(data.REGIONS.values())
    assert set(panel.channel) == set(data.CHANNELS.values())
    assert set(panel.customer) == set(data.CUSTOMERS)
    assert panel.sku.str.fullmatch(r"[A-Z]{3}-\d{3}").all()


@pytest.mark.parametrize("fix, count", [
    ("negative quantity; sign flipped", 490),
    ("quantity in packs of 10 (price 10x, invoice balances); units x10", 385),
    ("quantity typed 10x or 100x; used revenue / price", 368),
    ("missing quantity; recovered as revenue / price", 2545),
    ("missing quantity with zero price and revenue; zero order", 619),
])
def test_quantity_fix_counts(panel, fix, count):
    assert (panel.unit_fix == fix).sum() == count


def test_key_and_flag_counts(panel):
    assert (panel.region_fix != "").sum() == 723
    assert (panel.date_fix != "").sum() == 30
    assert panel.shortage_unreported.sum() == 1925
    assert (panel.sku == "PMP-004").any() and (panel.business_unit[panel.sku == "PMP-004"] == "Advanced Manufacturing").all()


def test_demand_is_non_negative_and_unknown_stays_unknown(panel):
    assert (panel.demand.dropna() >= 0).all()
    unknown = panel.demand_src == "unknown"
    assert unknown.sum() == 379 and panel.demand[unknown].isna().all()
    assert (panel.demand == 0).sum() == 36145


def test_invoices_balance_after_cleaning(panel):
    erp = panel[panel.Record_ID.notna() & panel.units_clean.notna() & panel.price_clean.notna()]
    assert ((erp.revenue_clean - erp.units_clean * erp.price_clean).abs() <= 0.011).all()


def test_ledger_agrees_with_cleaned_history(panel):
    m = panel[panel.Requested_Units.notna() & panel.units_clean.notna()]
    diff = m.units_clean - m.Shipped_Units
    assert (diff == 0).mean() > 0.99
    off = m[diff != 0]
    assert off.unit_fix.str.startswith("quantity in packs of 10").all()
    assert (diff[diff != 0].abs() <= 5).all()


def test_ledger_demand_is_requested_units(panel):
    led = panel[panel.demand_src.str.startswith("ledger requested")]
    assert (led.demand == led.Requested_Units).all()


def test_macro_cleaning(data_dir):
    m, fixes = macro.clean_macro(data_dir)
    assert m.index.is_unique and len(m) == 113 and not m.isna().any().any()
    assert m.at[pd.Period("2023-05", "M"), "ISM_Manufacturing_PMI"] == pytest.approx(47.9)
    assert m.loc["2019", "Auto_Production_YoY_Pct"].abs().min() > 1
    assert len(fixes) == 8


def test_submission_file_meets_the_brief(data_dir):
    path = FORECASTS / "submission.csv"
    if not path.exists():
        pytest.skip("no forecast built yet")
    sub = pd.read_csv(path, dtype={"Date": str, "SKU_ID": str, "Region": str}, keep_default_na=False)
    test = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    forecast.check_submission(sub, test)


def test_forecast_rules_and_ranges():
    d = latest_detail()
    eol = d.rule.str.contains("after end of life")
    lost = d.rule.str.contains("lost account")
    assert eol.sum() == 156 and (d.P50[eol] == 0).all()
    assert lost.sum() == 304 and (d.P50[lost] == 0).all()
    assert d.rule.str.contains("new SKU").sum() == 117
    assert (d.P10 <= d.P50).all() and (d.P50 <= d.P90).all()


def test_profile_next12_uses_the_calendar_window():
    prof = pd.read_csv(ROOT / "outputs" / "pipeline" / "series_profile.csv")
    d = latest_detail()
    window = {str(data.LAST + h) for h in range(1, 13)}
    want = d[d.Date.astype(str).isin(window)].groupby(["SKU_ID", "Region"]).P50.sum()
    got = prof.set_index(["sku", "region"]).forecast_next12.dropna()
    assert (got.reindex(want.index).fillna(0) == want).all()
    launch = prof[prof.sku == "THM-012"]
    assert launch.forecast_next12.sum() == want[want.index.get_level_values(0) == "THM-012"].sum()


def test_backtest_metadata_frozen_at_origin(panel, master):
    from celeris import backtest
    months = pd.period_range(data.FIRST, data.LAST, freq="M")
    pairs = panel.pivot(index="month", columns=["sku", "region"], values="demand").reindex(months).columns
    origin = pd.Period("2022-10", "M")
    names, codes = backtest._series_codes(panel, pairs, master, origin)
    first = panel.groupby(["sku", "region"]).month.min().reindex(pairs)
    later = (first > origin).to_numpy()
    assert later.sum() > 0
    assert names.customer[later].isna().all() and (codes.customer[later] == -1).all()
    assert names.customer[~later].notna().all()


def test_backtest_panel_keeps_versions_loaded_by_the_cutoff(panel, data_dir):
    origin = pd.Period("2022-10", "M")
    cutoff = (origin + 1).to_timestamp() + pd.Timedelta(days=3)
    raw = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    loads = pd.to_datetime(raw.Load_Timestamp).groupby(raw.Record_ID).agg(["min", "max"])
    corrected_later = set(loads.index[(loads["min"] < cutoff) & (loads["max"] >= cutoff)])
    asof = data.build_panel(data_dir, as_of=cutoff)
    seen = asof[(asof.month <= origin) & (asof.available < cutoff)]
    assert (pd.to_datetime(seen.available) < cutoff).all()
    kept = corrected_later & set(seen.Record_ID.dropna())
    assert len(kept) == 11
    latest_only = panel[(panel.month <= origin) & (panel.available < cutoff)]
    assert not kept & set(latest_only.Record_ID.dropna())


def test_anomaly_register(panel, master, data_dir):
    events = pd.read_csv(data_dir / "events_calendar.csv", dtype=str, keep_default_na=False)
    reg = anomalies.build(panel, master, events)
    counts = reg.groupby("type").size()
    assert counts["quantity in packs of ten"] == 385
    assert counts["negative quantity"] == 490
    assert counts["lost account"] == 16
    assert counts["account switch"] == 23
    assert counts["stockout (in ledger)"] == 5830
    assert reg.anomaly_id.is_unique
    assert set(reg.kind) >= {"data error", "real event", "outlier"}

"""Data-quality report: every check on every source file, rows affected, the action taken, and
key counts before and after cleaning. Written as JSON (machine-readable) and as a flat CSV for the
Data health view."""
import re

import numpy as np
import pandas as pd

from . import data


def _issue(rows, file, check, n, action, example=""):
    rows.append({"file": file, "check": check, "rows_affected": int(n), "action": action, "example": str(example)})


def report(data_dir, panel, macro_fixes):
    D = data_dir
    issues = []
    raw = pd.read_csv(D / "train.csv", dtype=str, keep_default_na=False)
    latest = (raw.assign(_r=np.arange(len(raw))).sort_values(["Load_Timestamp", "_r"], kind="stable")
              .drop_duplicates("Record_ID", keep="last"))
    copies = raw.Record_ID.value_counts()
    dup = raw[raw.Record_ID.isin(copies[copies > 1].index)]
    differs = dup.groupby("Record_ID").nunique().drop(columns="Load_Timestamp").max(axis=1) > 1
    f = "train.csv"
    _issue(issues, f, "repeated Record_ID: identical copy", (~differs).sum(), "keep the latest load", "")
    _issue(issues, f, "repeated Record_ID: revised version", differs.sum(), "keep the latest load (rule 2)", "")
    nonstd = ~latest.Date.str.strip().str.fullmatch(r"\d{4}-\d{2}")
    _issue(issues, f, "Date in another format", nonstd.sum(), "parsed (7 formats)", latest.Date[nonstd].iloc[0])
    _issue(issues, f, "Year/Month disagree with Date", panel.year_month_conflict.sum(), "kept Date (rule 1)", "")
    _issue(issues, f, "Date in 2062", (panel.date_fix != "").sum(), "corrected to 2026 from the Year field", "2062-01")
    sku_bad = ~latest.SKU_ID.str.fullmatch(r"[A-Z]{3}-\d{3}")
    _issue(issues, f, "SKU_ID not in AAA-999 form", sku_bad.sum(), "upper-cased, trimmed and padded", latest.SKU_ID[sku_bad].iloc[0])
    regions = set(data.REGIONS.values())
    reg_bad = ~latest.Region.isin(regions) & latest.Region.str.strip().ne("")
    _issue(issues, f, "Region label variant", reg_bad.sum(), "mapped to the six regions", latest.Region[reg_bad].iloc[0])
    blank = latest.Region.str.strip().eq("")
    _issue(issues, f, "Region blank", blank.sum(), f"{(panel.region_fix != '').sum()} inferred, rest dropped", "")
    ch_bad = ~latest.Sales_Channel.isin(set(data.CHANNELS.values()))
    _issue(issues, f, "Sales_Channel variant", ch_bad.sum(), "mapped to the four channels", latest.Sales_Channel[ch_bad].iloc[0])
    cu_bad = ~latest.Customer_Name.isin(data.CUSTOMERS)
    _issue(issues, f, "Customer_Name variant", cu_bad.sum(),
           f"{latest.Customer_Name.nunique()} spellings matched to 12 accounts", latest.Customer_Name[cu_bad].iloc[0])
    _issue(issues, f, "Product_Family blank", latest.Product_Family.eq("").sum(), "taken from sku_master", "")
    _issue(issues, f, "SKU_Description blank", latest.SKU_Description.eq("").sum(), "taken from sku_master", "")
    units = pd.to_numeric(latest.Units_Sold.str.replace(",", "", regex=False), errors="coerce")
    _issue(issues, f, "Units_Sold with thousands separator", latest.Units_Sold.str.contains(",").sum(), "parsed", "9,600")
    for fix, n in panel.unit_fix[panel.unit_fix != ""].value_counts().items():
        _issue(issues, f, f"Units_Sold: {fix.split(';')[0]}", n, fix.split(";", 1)[-1].strip(), "")
    _issue(issues, f, "Units_Sold unrecoverable", (panel.demand_src == "unknown").sum(), "left unknown (not zero)", "")
    for fix, n in panel.price_fix[panel.price_fix != ""].value_counts().items():
        _issue(issues, f, f"Unit_Price_USD: {fix.split(';')[0]}", n, fix.split(";", 1)[-1].strip(), "")
    for fix, n in panel.revenue_fix[panel.revenue_fix != ""].value_counts().items():
        _issue(issues, f, f"Revenue_USD: {fix}", n, "recomputed as units x price", "")
    _issue(issues, f, "Business_Unit differs from master (PMP-004)", int((panel.sku == "PMP-004").sum()),
           "master corrected to Advanced Manufacturing", "PMP-004")

    test = pd.read_csv(D / "test.csv", dtype=str, keep_default_na=False)
    master = pd.read_csv(D / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    f = "test.csv"
    _issue(issues, f, "repeated keys", test.duplicated(["Date", "SKU_ID", "Region"]).sum(), "none found", "")
    after = test.SKU_ID.map(master.EOL_Date)
    _issue(issues, f, "rows after the SKU's end of life", ((after != "") & (test.Date > after)).sum(), "forecast zero (rule 5)", "")
    new = test.SKU_ID.isin(master.index[master.Lifecycle_Status == "Planned Launch"])
    _issue(issues, f, "rows for SKUs with no history (planned launches)", new.sum(), "forecast from predecessor", "")
    _issue(issues, f, "Business_Unit differs from master (PMP-004)", (test.Business_Unit != test.SKU_ID.map(master.Business_Unit)).sum(),
           "master corrected", "PMP-004")

    f = "sku_master.csv"
    _issue(issues, f, "Business_Unit conflicts with transactions", 1, "corrected to Advanced Manufacturing", "PMP-004")
    launch = panel.sku.map(master.Launch_Date)
    pre = panel[(launch != "") & (panel.month.astype(str) < launch) & panel.Record_ID.notna()]
    _issue(issues, f, "sales before the listed Launch_Date", len(pre), "kept and flagged", "BSS-018")

    ledger = pd.read_csv(D / "inventory_stockouts.csv")
    f = "inventory_stockouts.csv"
    fr = 100 * ledger.Shipped_Units / (ledger.Requested_Units + ledger.Carried_In_Units)
    gap = (fr - ledger.Fill_Rate_Pct).abs()
    _issue(issues, f, "Fill_Rate_Pct differs from its formula by more than 1 point", (gap > 1).sum(), "recomputed",
           f"median gap {gap.median():.2f}, max {gap.max():.1f}")
    bal = ledger.Requested_Units + ledger.Carried_In_Units - ledger.Shipped_Units - ledger.Backordered_Units - ledger.Lost_Units
    _issue(issues, f, "lost units do not balance", (bal != 0).sum(), "none found", "")
    _issue(issues, f, "ledger months with no ERP row", (panel.demand_src == "ledger requested (no ERP row)").sum(),
           "demand = requested units", "")
    _issue(issues, f, "unreported stockout months (Electrical Assemblies, chip shortage)", panel.shortage_unreported.sum(),
           "left out of model training", "")
    f = "macro_indicators.csv"
    for fx in macro_fixes:
        _issue(issues, f, f"{fx['indicator']} {fx['month']}", 1 if fx["indicator"] != "Auto_Production_YoY_Pct" else 12,
               fx["fix"], "")
    f = "events_calendar.csv"
    ev = pd.read_csv(D / "events_calendar.csv", dtype=str, keep_default_na=False)
    _issue(issues, f, "Start_Date given as a day (YYYY-MM-DD)", ev.Start_Date.str.len().eq(10).sum(), "used as days in the month", "")
    _issue(issues, f, "open-ended events (blank End_Date)", ev.End_Date.eq("").sum(), "treated as continuing", "EV-052")

    erp = panel[panel.Record_ID.notna()]
    m = panel[panel.Requested_Units.notna() & panel.Record_ID.notna()]
    rawu = pd.to_numeric(m.units_raw.str.replace(",", "", regex=False), errors="coerce")
    before_after = {
        "rows": {"raw": len(raw), "after removing repeated loads": len(latest), "clean month-SKU-region rows": len(panel)},
        "unique month-SKU-region keys": {"before": int((~latest.duplicated(["Date", "SKU_ID", "Region"])).sum()), "after": len(panel)},
        "region label variants": {"before": int(latest.Region.nunique()), "after": int(panel.region.nunique())},
        "sales channel labels": {"before": int(latest.Sales_Channel.nunique()), "after": int(panel.channel.nunique())},
        "customer spellings": {"before": int(latest.Customer_Name.nunique()), "after": int(panel.customer.nunique())},
        "SKU_ID spellings": {"before": int(latest.SKU_ID.nunique()), "after": int(panel.sku.nunique())},
        "missing quantities": {"before": int(units.isna().sum()), "after": int(erp.units_clean.isna().sum())},
        "negative quantities": {"before": int((units < 0).sum()), "after": int((erp.units_clean < 0).sum())},
        "invoices where units x price != revenue": {
            "before": int(((pd.to_numeric(latest.Revenue_USD, errors="coerce") - units * pd.to_numeric(latest.Unit_Price_USD, errors="coerce")).abs() > 0.011).sum()),
            "after": int(((erp.revenue_clean - erp.units_clean * erp.price_clean).abs() > 0.011).sum())},
        "ledger months where ERP units = shipped units (%)": {
            "before": round(100 * float((rawu[rawu.notna()] == m.Shipped_Units[rawu.notna()]).mean()), 2),
            "after": round(100 * float((m.units_clean[m.units_clean.notna()] == m.Shipped_Units[m.units_clean.notna()]).mean()), 2)},
        "months with known demand": {"after": int(panel.demand.notna().sum())},
        "zero-order months": {"after": int(panel.demand.eq(0).sum())},
    }
    files = {}
    for name in ("train.csv", "test.csv", "sku_master.csv", "events_calendar.csv", "inventory_stockouts.csv",
                 "macro_indicators.csv", "sample_submission.csv"):
        t = pd.read_csv(D / name, dtype=str, keep_default_na=False)
        files[name] = {"rows": len(t), "columns": list(t.columns),
                       "blank_cells": {c: int(t[c].str.strip().eq("").sum()) for c in t.columns if t[c].str.strip().eq("").any()}}
    issues = pd.DataFrame(issues)
    return {"files": files, "before_after": before_after, "issues": issues.to_dict("records")}, issues

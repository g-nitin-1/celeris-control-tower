"""Tables the dashboard reads, written by run_pipeline.py into outputs/pipeline/."""
import numpy as np
import pandas as pd

from .data import FIRST, LAST

PRICE_RISE = {2027: 0.045, 2028: 0.040}  # EV-059 and EV-065: list-price increases on 1 January


def history(panel):
    """Clean history: one row per month, SKU and region inside each series' span, including months
    with no record at all (record_status = 'no record'), which are not zero orders (rule 3)."""
    span = panel.groupby(["sku", "region"]).month.agg(["min", "max"])
    keys = pd.DataFrame([(m, s, r) for (s, r), row in span.iterrows()
                         for m in pd.period_range(row["min"], row["max"], freq="M")], columns=["month", "sku", "region"])
    h = keys.merge(panel, on=["month", "sku", "region"], how="left")
    for col in ("family", "business_unit", "sku_description", "powertrain", "channel", "customer"):
        h[col] = h.groupby(["sku", "region"])[col].transform(lambda s: s.ffill().bfill())
    no_row = h.Record_ID.isna() & h.Requested_Units.isna()
    h["record_status"] = np.select(
        [no_row, h.demand.isna(), h.demand.eq(0)], ["no record", "quantity unknown", "zero order"], "order")
    for col in ("unit_fix", "price_fix", "revenue_fix", "region_fix", "date_fix"):
        h[col] = h[col].fillna("")
    for col in ("shortage_unreported", "year_month_conflict", "date_nonstandard"):
        h[col] = h[col].eq(True)
    period = np.where((h.month.dt.year == 2022) & (h.month.dt.month >= 7), "2022H2", h.month.dt.year.astype(str))
    ref = panel.dropna(subset=["ref_price"]).assign(
        period=lambda d: np.where((d.month.dt.year == 2022) & (d.month.dt.month >= 7), "2022H2", d.month.dt.year.astype(str)))
    ref = ref.groupby(["sku", "period"]).ref_price.first()
    list_price = pd.Series([ref.get((s, p), np.nan) for s, p in zip(h.sku, period)], index=h.index)
    h["price_usd"] = h.price_clean.fillna(list_price).round(2)
    out = pd.DataFrame({
        "month": h.month.astype(str), "sku": h.sku, "region": h.region, "family": h.family,
        "business_unit": h.business_unit, "sku_description": h.sku_description, "powertrain": h.powertrain,
        "channel": h.channel, "customer": h.customer, "record_status": h.record_status,
        "units_shipped": h.units_clean, "demand": h.demand, "demand_source": h.demand_src.fillna("no record"),
        "price_usd": h.price_usd, "revenue_usd": h.revenue_clean, "demand_value_usd": (h.demand * h.price_usd).round(2),
        "requested_units": h.Requested_Units, "ledger_shipped_units": h.Shipped_Units, "backordered_units": h.Backordered_Units,
        "lost_units": h.Lost_Units, "backorder_carried_in": h.backorder_in, "stockout_reason": h.Reason.fillna(""),
        "shortage_unreported": h.shortage_unreported, "unit_fix": h.unit_fix, "price_fix": h.price_fix,
        "revenue_fix": h.revenue_fix, "region_fix": h.region_fix, "date_fix": h.date_fix,
        "year_month_conflict": h.year_month_conflict, "date_nonstandard": h.date_nonstandard, "record_id": h.Record_ID.fillna(""),
    })
    return out.sort_values(["sku", "region", "month"]).reset_index(drop=True)


def stockouts(data_dir, panel):
    led = pd.read_csv(data_dir / "inventory_stockouts.csv")
    led["Fill_Rate_Recomputed_Pct"] = (100 * led.Shipped_Units / (led.Requested_Units + led.Carried_In_Units)).round(1)
    key = panel.assign(Date=panel.month.astype(str)).set_index(["Date", "sku", "region"])
    idx = pd.MultiIndex.from_frame(led[["Date", "SKU_ID", "Region"]])
    led["erp_units"] = key.units_clean.reindex(idx).to_numpy()
    led["in_erp"] = key.Record_ID.reindex(idx).notna().to_numpy()
    for col in ("family", "customer", "channel"):
        led[col] = key[col].reindex(idx).to_numpy()
    return led


def master_clean(data_dir, panel):
    m = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False)
    family_bu = m.groupby("Product_Family").Business_Unit.agg(lambda s: s.mode().iloc[0])
    fixed = m.Business_Unit != m.Product_Family.map(family_bu)
    m["Business_Unit_Fix"] = np.where(fixed, "was " + m.Business_Unit + "; transactions and family say "
                                      + m.Product_Family.map(family_bu), "")
    m["Business_Unit"] = m.Product_Family.map(family_bu)
    sales = panel[panel.Record_ID.notna()].groupby("sku").month.agg(["min", "max"])
    m["First_Sale"] = m.SKU_ID.map(sales["min"].astype(str)).fillna("")
    m["Last_Sale"] = m.SKU_ID.map(sales["max"].astype(str)).fillna("")
    succ = m[m.Replaces_SKU != ""].set_index("Replaces_SKU").SKU_ID
    m["Successor"] = m.SKU_ID.map(succ).fillna("")
    launch = panel.sku.map(m.set_index("SKU_ID").Launch_Date)
    pre = panel[(launch != "") & (panel.month.astype(str) < launch) & panel.Record_ID.notna()].groupby("sku").size()
    m["Rows_Before_Launch"] = m.SKU_ID.map(pre).fillna(0).astype(int)
    return m


def forecast_table(detail, panel, master):
    """Forecast with projected list prices (rises of 4.5% in Jan 2027 and 4.0% in Jan 2028) and revenue."""
    price26 = (panel[panel.month.dt.year == LAST.year].dropna(subset=["ref_price"]).groupby("sku").ref_price.last())
    latest = panel.dropna(subset=["ref_price"]).sort_values("month").groupby("sku").ref_price.last()
    base = latest.copy()
    base.update(price26)
    pred = master.Replaces_SKU
    sku_base = detail.SKU_ID.map(base)
    sku_base = sku_base.fillna(detail.SKU_ID.map(pred).map(base))
    year = detail.Date.str[:4].astype(int)
    factor = np.ones(len(detail))
    for y, rise in PRICE_RISE.items():
        factor = factor * np.where(year >= y, 1 + rise, 1)
    t = detail.copy()
    t["Business_Unit"] = t.Product_Family.map(master.reset_index().groupby("Product_Family").Business_Unit.agg(lambda s: s.mode().iloc[0]))
    t["Powertrain"] = t.SKU_ID.map(master.Powertrain_Application)
    t["price_usd"] = (sku_base * factor).round(2)
    t["price_note"] = np.where(detail.SKU_ID.map(base).isna(), "predecessor's price (new SKU)", "list price with announced rises")
    for q in ("P10", "P50", "P90"):
        t[f"revenue_{q.lower()}_usd"] = (t[q] * t.price_usd).round(2)
    return t

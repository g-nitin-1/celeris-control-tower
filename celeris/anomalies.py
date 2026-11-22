"""Anomaly register: every flagged point or series, whether it is a data error (corrected), a real
event (kept and modelled or kept out of training) or an unexplained outlier (kept and flagged),
with the evidence and the action taken. Read by the Anomaly monitor view."""
import numpy as np
import pandas as pd

from . import backtest
from .data import FIRST, LAST

COLUMNS = ["kind", "type", "month", "sku", "region", "family", "customer", "channel",
           "value_before", "value_after", "measure", "reason", "action"]
UNIT_FIXES = {
    "negative quantity; sign flipped": (
        "negative quantity", "Sizes are normal; where the stockout ledger has the month, units = -shipped"),
    "quantity in packs of 10 (price 10x, invoice balances); units x10": (
        "quantity in packs of ten", "Price exactly 10x the list price and the invoice balances; units about 0.1x "
                                    "the series' usual level; ledger: units = shipped / 10"),
    "quantity typed 10x or 100x; used revenue / price": (
        "quantity typed 10x or 100x", "Revenue / price gives a normal quantity; the ledger confirms the 100x cases"),
    "missing quantity; recovered as revenue / price": (
        "missing quantity", "Quantity blank or '-', but revenue / price is a whole number"),
    "missing quantity with zero price and revenue; zero order": (
        "missing quantity", "Quantity blank with zero price and zero revenue, like every recorded zero order"),
}
EVENT_TYPES = {"buying ahead": "buying ahead of a price rise", "strike": "customer strike", "Red Sea": "shipping disruption"}


def _rows(df, kind, type_, before, after, measure, reason, action, month=None):
    if len(df) == 0:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame({
        "kind": kind, "type": type_,
        "month": df.month.astype(str).to_numpy() if month is None else month,
        "sku": df.sku.to_numpy(), "region": df.region.to_numpy(), "family": df.family.to_numpy(),
        "customer": df.customer.to_numpy(), "channel": df.channel.to_numpy(),
        "value_before": np.asarray(before, dtype=object), "value_after": np.asarray(after, dtype=object),
        "measure": measure, "reason": reason, "action": action})


def _holiday_months(events):
    """{year: {(region, month)}} for holiday events, plus the yearly North American July and
    European August shutdowns."""
    out = {}
    for r in events[events.Event_Type == "Holiday"].itertuples():
        start = pd.Period(r.Start_Date[:7], "M")
        end = pd.Period(r.End_Date[:7], "M") if r.End_Date else start
        for m in pd.period_range(start, end, freq="M"):
            out.setdefault(m.year, set()).add((r.Scope_Value, m.month))
    for y in range(FIRST.year, LAST.year + 1):
        out.setdefault(y, set()).update({("North America", 7), ("Europe", 8)})
    return out


def _pivot(panel):
    months = pd.period_range(FIRST, LAST, freq="M")
    return panel.pivot(index="month", columns=["sku", "region"], values="demand").reindex(months)


def build(panel, master, events, forecast_detail=None):
    P = panel
    out = []
    raw_units = pd.to_numeric(P.units_raw.str.replace(",", "", regex=False), errors="coerce")

    # --- data errors (corrected)
    for fix, (kind_type, why) in UNIT_FIXES.items():
        s = P[P.unit_fix == fix]
        out.append(_rows(s, "data error", kind_type, raw_units[s.index], s.units_clean, "units", why, "corrected"))
    s = P[P.demand_src == "unknown"]
    out.append(_rows(s, "data error", "quantity lost", np.nan, np.nan, "units",
                     "Quantity and revenue both missing; Latin America ERP migration, Mar-May 2023 (EV-033)",
                     "left unknown, not treated as zero"))
    for fix in sorted(set(P.price_fix) - {""}):
        s = P[P.price_fix == fix]
        out.append(_rows(s, "data error", "price error", s.price, s.price_clean, "USD per unit", fix,
                         "corrected; affects revenue only"))
    for fix in sorted(set(P.revenue_fix) - {""}):
        s = P[P.revenue_fix == fix]
        out.append(_rows(s, "data error", "revenue error", s.revenue, s.revenue_clean, "USD", fix,
                         "recomputed as units x price"))
    s = P[P.region_fix != ""]
    out.append(_rows(s, "data error", "blank region", "", s.region, "region",
                     "Exactly one region fits the SKU, customer, channel and month", "region filled in"))
    s = P[P.date_fix != ""]
    out.append(_rows(s, "data error", "impossible date", "2062-" + s.month.dt.strftime("%m"), s.month.astype(str), "month",
                     "Year field says 2026 and the row was loaded the month after that 2026 month", "corrected to 2026"))

    # --- stockouts and unconstrained demand
    s = P[P.demand_src.str.startswith("ledger requested")]
    shipped = s.units_clean.fillna(s.Shipped_Units)
    why = (s.Reason.fillna("") + ": requested " + s.Requested_Units.astype("Int64").astype(str) + ", shipped "
           + s.Shipped_Units.astype("Int64").astype(str) + ", backordered " + s.Backordered_Units.astype("Int64").astype(str)
           + ", lost " + s.Lost_Units.astype("Int64").astype(str))
    out.append(_rows(s, "real event", "stockout (in ledger)", shipped, s.demand, "units", why.to_numpy(),
                     "demand = requested units"))
    s = P[P.demand_src.isin(["shipment minus carried-in backorder", "ambiguous: shipment below carried-in backorder"])]
    out.append(_rows(s, "real event", "backorder delivered late", s.units_clean, s.demand, "units",
                     ("Shipments include " + s.backorder_in.astype("Int64").astype(str) + " units backordered the month before").to_numpy(),
                     np.where(s.demand.isna(), "demand left unknown (shipment below the backorder)",
                              "carried-in backorder removed from demand")))
    s = P[P.shortage_unreported]
    out.append(_rows(s, "real event", "unreported stockout", s.units_clean, s.units_clean, "units",
                     "Electrical Assemblies in the chip shortage (EV-019) with no ledger row; such months run at "
                     "0.73x normal against 1.12x for ledger months", "kept as shipped; left out of model training"))

    # --- one-off events kept out of training
    for ev in backtest.TRAINING_EXCLUSIONS:
        sel = P.month.astype(str).isin(ev["months"]) & P.demand.notna()
        for col, allowed in (ev["scope"] or {}).items():
            sel &= P[col].isin(allowed)
        name = next(v for k, v in EVENT_TYPES.items() if k in ev["why"])
        s = P[sel]
        out.append(_rows(s, "real event", name, s.demand, s.demand, "units", ev["why"],
                         "kept; left out of model training"))
    covid = events[events.Description.str.contains("COVID")]
    for r in covid.itertuples():
        a, b = pd.Period(r.Start_Date[:7], "M"), pd.Period(r.End_Date[:7], "M")
        s = P[(P.region == r.Scope_Value) & P.month.between(a, b) & P.demand.notna()]
        out.append(_rows(s, "real event", "COVID-19 lockdown", s.demand, s.demand, "units",
                         f"{r.Description} ({r.Event_ID})", "kept and flagged; before the model's training window"))
    piv = _pivot(P)
    mea = [c for c in piv.columns if c[1] == "Middle East & Africa"]
    first = P[P.region == "Middle East & Africa"].sort_values("month").groupby(["sku", "region"]).head(1)
    lvl22 = piv.loc["2022-01":"2022-12", mea].mean()
    out.append(_rows(first, "real event", "market launch", np.nan, lvl22.reindex(list(zip(first.sku, first.region))).to_numpy().round(1),
                     "units/month in 2022", "New sales region opened Jan 2022 (EV-024); region demand ramped from 1.5k "
                     "to 11.9k units a month during 2022", "kept; the region is mature in the forecast window"))
    hel = [c for c in piv.columns if c[1] == "India"]
    hi = P[(P.customer == "Helios Auto Parts") & (P.region == "India") & (P.month == pd.Period("2025-09", "M"))]
    if len(hi):
        keys = list(zip(hi.sku, hi.region))
        before = piv.loc["2024-09":"2025-08"].mean().reindex(keys).round(1).to_numpy()
        after = piv.loc["2025-09":].mean().reindex(keys).round(1).to_numpy()
        out.append(_rows(hi, "real event", "capacity increase", before, after, "units/month",
                         "Second Indian assembly line (EV-052): +17.4% year on year against -3.4% for other "
                         "Indian customers", "kept; the new level is in the model's recent-level features"))

    # --- outliers
    A = piv.to_numpy(float)
    med = np.nanmedian(np.where(A > 0, A, np.nan), axis=0)
    known = np.isfinite(A)
    rate = np.where(known.sum(0) > 0, ((A > 0) & known).sum(0) / np.maximum(known.sum(0), 1), 0)
    monthly = rate > 0.9
    ratio = A / med
    for label, mask, why, action in (
            ("one-off large order", (ratio > 5) & (A >= 20), "{r:.1f}x the series' usual month; no dip before or after",
             "kept and flagged; the L1 loss limits its pull on the model"),
            ("unexplained low month", (ratio < 0.2) & (A > 0), "{r:.2f}x the series' usual month",
             "kept and flagged")):
        ii, jj = np.nonzero(mask & monthly[None, :])
        pts = pd.DataFrame({"month": piv.index[ii], "sku": piv.columns.get_level_values(0)[jj],
                            "region": piv.columns.get_level_values(1)[jj], "r": ratio[ii, jj], "val": A[ii, jj]})
        pts = pts.merge(P[["month", "sku", "region", "family", "customer", "channel", "demand_src", "shortage_unreported"]],
                        on=["month", "sku", "region"])
        if label == "unexplained low month":
            pts = pts[(pts.demand_src == "shipment") & ~pts.shortage_unreported]
        out.append(_rows(pts, "outlier", label, pts.val, pts.val, "units",
                         [why.format(r=x) for x in pts.r], action))

    # --- series-level patterns
    srt = P.sort_values("month")
    sw = srt.groupby(["sku", "region"]).customer.nunique()
    for sku, region in sw[sw > 1].index:
        seg = srt[(srt.sku == sku) & (srt.region == region)]
        change = seg[seg.customer != seg.customer.shift()].iloc[1]
        b = seg[(seg.month < change.month) & (seg.month >= change.month - 12)].demand.mean()
        a = seg[(seg.month >= change.month) & (seg.month < change.month + 12)].demand.mean()
        prev = seg[seg.month < change.month].customer.iloc[-1]
        out.append(_rows(seg[seg.month == change.month], "real event", "account switch", prev, change.customer, "customer",
                         f"New customer orders {a / b:.2f}x the previous customer's volume (12-month averages); "
                         "ordering cadence unchanged", "kept; the model's recent levels follow the new account"))
    pos = A > 0
    last_pos = np.where(pos.any(0), len(A) - 1 - np.argmax(pos[::-1], axis=0), -1)
    zero_run = ((A == 0) & (np.arange(len(A))[:, None] > last_pos)).sum(0)
    for j in np.flatnonzero(zero_run >= 10):
        sku, region = piv.columns[j]
        last = piv.index[last_pos[j]]
        seg = P[(P.sku == sku) & (P.region == region)].sort_values("month").tail(1)
        seg = seg.assign(month=last + 1)
        before = np.nanmean(A[max(0, last_pos[j] - 11): last_pos[j] + 1, j])
        out.append(_rows(seg, "real event", "lost account", round(before, 1), 0, "units/month",
                         f"No orders for {zero_run[j]} months after {last}", "forecast zero"))
    def order_rate(block):
        known_ = block.notna()
        return ((block > 0) & known_).sum() / known_.sum().replace(0, np.nan)
    early, late = order_rate(piv.loc["2019-01":"2021-12"]), order_rate(piv.loc["2024-01":"2026-10"])
    band = lambda x: pd.cut(x, [-0.01, 0.2, 0.4, 0.6, 0.9, 1.0], labels=False)
    both = pd.DataFrame({"e": early, "l": late}).dropna()
    changed = both[band(both.e) != band(both.l)]
    seg = P[(P.month == pd.Period("2024-01", "M"))].set_index(["sku", "region"])
    keys = [k for k in changed.index if k in seg.index]
    s = seg.loc[keys].reset_index()
    out.append(_rows(s, "real event", "ordering cadence change", (100 * changed.e.reindex(keys)).round(0).to_numpy(),
                     (100 * changed.l.reindex(keys)).round(0).to_numpy(), "% of months with an order",
                     "Order frequency changed between 2019-21 and 2024-26", "the order-cycle method uses the last 24 months"))

    # --- product master against transactions
    bu = master.Business_Unit
    s = P[(P.sku == "PMP-004")].sort_values("month").groupby(["sku", "region"]).head(1)
    out.append(_rows(s, "data error", "master data conflict", bu.get("PMP-004", ""), "Advanced Manufacturing", "business unit",
                     "All 524 history rows and 114 test rows say Advanced Manufacturing, as does every other Precision "
                     "Machined Parts SKU", "business unit corrected in the clean master"))
    launch = P.sku.map(master.Launch_Date)
    s = P[(launch != "") & (P.month.astype(str) < launch) & P.Record_ID.notna()]
    out.append(_rows(s, "data error", "sale before listed launch", s.demand, s.demand, "units",
                     ("Launch_Date in the master is " + launch[s.index]).to_numpy(), "kept and flagged"))

    # --- future events in the forecast window
    if forecast_detail is not None:
        f = forecast_detail[forecast_detail.rule.str.contains("customer shutdown")]
        if len(f):
            g = f.rename(columns={"Date": "month", "SKU_ID": "sku", "Region": "region", "Product_Family": "family",
                                  "Customer_Name": "customer", "Sales_Channel": "channel"})
            out.append(_rows(g, "real event (forecast)", "customer shutdown", g.order_cycle.round(1), g.P50, "units",
                             "Planned retooling shutdown at Orion Driveline North American plants (EV-062)",
                             "forecast scaled down like the Nexon strike", month=g.month.to_numpy()))

    reg = pd.concat([o for o in out if len(o)], ignore_index=True)
    # A low month is only "unexplained" if no real event or holiday covers it.
    explained = set(zip(reg.month[reg.kind == "real event"], reg.sku[reg.kind == "real event"],
                        reg.region[reg.kind == "real event"]))
    holiday = _holiday_months(events)
    low = reg.type == "unexplained low month"
    covered = [(m, s, r) in explained or (r, int(m[5:7])) in holiday.get(int(m[:4]), set()) or
               (r == "Middle East & Africa" and m < "2023-01") for m, s, r in zip(reg.month, reg.sku, reg.region)]
    reg = reg[~(low & np.array(covered, dtype=bool))]
    reg = reg.sort_values(["month", "sku", "region", "kind", "type"], kind="stable").reset_index(drop=True)
    reg.insert(0, "anomaly_id", [f"A{i:05d}" for i in range(1, len(reg) + 1)])
    return reg

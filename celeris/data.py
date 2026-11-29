"""Build the cleaned monthly demand panel from the raw Celeris CSVs.

The panel has one row per delivery month, SKU and region. Every correction is
kept in a flag column (date_fix, region_fix, unit_fix, demand_src) so the Data
health and Anomaly views can show what changed and why.

demand is estimated unconstrained demand: the stockout ledger's requested units
where the ledger covers the month, otherwise the cleaned shipment minus any
backorder carried in from the previous month.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

FIRST = pd.Period("2019-01", freq="M")
LAST = pd.Period("2026-10", freq="M")
KEY = ["month", "sku", "region"]
SHORTAGE = (pd.Period("2021-03", freq="M"), pd.Period("2022-09", freq="M"))
DATE_FORMATS = ("%Y-%m", "%Y/%m", "%m-%Y", "%m/%Y", "%b %Y", "%b-%Y", "%Y-%m-%d")
REGIONS = {
    "northamerica": "North America", "namerica": "North America", "na": "North America",
    "europe": "Europe", "eu": "Europe", "india": "India",
    "asiapacific": "Asia Pacific", "apac": "Asia Pacific",
    "latinamerica": "Latin America", "latam": "Latin America",
    "middleeastafrica": "Middle East & Africa", "middleeastandafrica": "Middle East & Africa",
    "mea": "Middle East & Africa",
}
CHANNELS = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "export": "Export",
}
CUSTOMERS = (
    "Apex Tier One", "Atlas Mideast Components", "Crestline Manufacturing", "Falcon Gulf Motors",
    "Helios Auto Parts", "Kestrel Mobility", "Meridian Assembly", "Nexon Motor Group",
    "Orion Driveline", "Quantum Drive Systems", "Solaris Automotive", "Vantara Auto",
)


def find_data_dir(root=None):
    """Return the folder holding the extracted CSVs: student_data/ in the project folder (what a plain
    unzip of the official ZIP creates) or */student_data/ one level down (what "Extract all" creates)."""
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    if (root / "student_data" / "train.csv").is_file():
        return root / "student_data"
    hits = sorted(root.glob("*/student_data/train.csv"))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected student_data/train.csv or one */student_data/train.csv under {root}, "
                                f"found {len(hits)} of the latter; unzip the official data ZIP there (see README)")
    return hits[0].parent


def _month(value):
    for fmt in DATE_FORMATS:
        try:
            return pd.Period(pd.to_datetime(value, format=fmt), freq="M")
        except (ValueError, TypeError):
            continue
    return None


def _sku(value):
    match = re.fullmatch(r"([A-Za-z]{3})[-_ ]?(\d{1,3})", value.strip())
    return f"{match[1].upper()}-{int(match[2]):03d}" if match else None


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _customer_lookup(names):
    """Map spelling variants (case, spacing, 'Inc.', one or two typos) to the 12 accounts."""
    def key(s):
        return re.sub(r"[^a-z]", "", re.sub(r"\binc\.?$", "", s.strip().lower()))
    canon = {key(c): c for c in CUSTOMERS}
    lookup = {}
    for name in names:
        k = key(name)
        best = min(canon, key=lambda c: _levenshtein(k, c))
        lookup[name] = canon[best] if _levenshtein(k, best) <= 2 else None
    return lookup


def build_panel(data_dir, as_of=None):
    """The cleaned panel. With as_of (a timestamp), only what had arrived before then: ERP rows
    loaded earlier, so each record keeps its latest version loaded by then, and ledger rows for
    months closed by then. Backtests use this, so a later correction cannot hide a record that
    was available at their cutoff."""
    data_dir = Path(data_dir)
    raw = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    master = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    ledger = pd.read_csv(data_dir / "inventory_stockouts.csv")
    if as_of is not None:
        as_of = pd.Timestamp(as_of)
        raw = raw[pd.to_datetime(raw.Load_Timestamp) < as_of].reset_index(drop=True)
        closed = (pd.PeriodIndex(ledger.Date, freq="M") + 1).to_timestamp() + pd.Timedelta(days=2)
        ledger = ledger[closed < as_of].reset_index(drop=True)

    # Rule 2: a repeated Record_ID is a repeated load; keep the latest.
    df = (raw.assign(_row=np.arange(len(raw)))
             .sort_values(["Load_Timestamp", "_row"], kind="stable")
             .drop_duplicates("Record_ID", keep="last")
             .drop(columns="_row")
             .reset_index(drop=True))

    # Rule 1: Date is authoritative. The 30 dates in 2062 are typos for 2026: their
    # Year field says 2026 and they were loaded the month after that 2026 month.
    parsed = df.Date.map({s: _month(s) for s in df.Date.unique()})
    bad = parsed.map(lambda p: p is None or not FIRST.year <= p.year <= LAST.year)
    parsed[bad] = [pd.Period(f"{y}-{int(m):02d}", freq="M") for y, m in zip(df.Year[bad], df.Month[bad])]
    df["month"] = pd.PeriodIndex(parsed.tolist(), freq="M")
    df["date_fix"] = np.where(bad, "impossible year in Date; used the Year and Month fields", "")
    df["date_nonstandard"] = ~df.Date.str.strip().str.fullmatch(r"\d{4}-\d{2}")
    df["year_month_conflict"] = ~bad & ((df.month.dt.year.astype(str) != df.Year) |
                                        (df.month.dt.month.astype(str) != df.Month))

    # Labels.
    df["sku"] = df.SKU_ID.map({s: _sku(s) for s in df.SKU_ID.unique()})
    df["region"] = df.Region.map({s: REGIONS.get(re.sub("[^a-z]", "", s.lower())) for s in df.Region.unique()})
    df["channel"] = df.Sales_Channel.map({s: CHANNELS.get(re.sub("[^a-z0-9]", "", s.lower()))
                                          for s in df.Sales_Channel.unique()})
    df["customer"] = df.Customer_Name.map(_customer_lookup(df.Customer_Name.unique()))

    # Numbers and price scale. Prices are one USD price per SKU and year (rule 4),
    # with Jul-Dec 2022 separate for the documented 6% surcharge.
    df["units_raw"] = df.Units_Sold
    df["units"] = pd.to_numeric(df.Units_Sold.str.replace(",", "", regex=False), errors="coerce")
    df["price"] = pd.to_numeric(df.Unit_Price_USD, errors="coerce")
    df["revenue"] = pd.to_numeric(df.Revenue_USD, errors="coerce")
    year, mon = df.month.dt.year, df.month.dt.month
    df["price_period"] = np.where((year == 2022) & (mon >= 7), "2022H2", year.astype(str))
    ref = (df[df.price > 0].groupby(["sku", "price_period"]).price
           .agg(lambda s: s.round(2).mode().iloc[0]).rename("ref_price"))
    df = df.join(ref, on=["sku", "price_period"])
    ratio = (df.price / df.ref_price).round(3)
    df["price_class"] = np.select(
        [df.price.eq(0), ratio.between(99, 101), ratio.between(9.9, 10.1), ratio.between(0.88, 0.90),
         ratio.between(0.999, 1.001)],
        ["zero", "x100", "x10", "x0.89", "ok"], "other")
    df["invoice_ratio"] = (df.revenue / (df.units * df.price)).round(3)

    # Quantity fixes. The stockout ledger confirms the first three (see analysis).
    units = df.units.copy()
    fix = pd.Series("", index=df.index, dtype=object)
    neg = df.units.lt(0)
    units[neg] = -df.units[neg]
    fix[neg] = "negative quantity; sign flipped"
    packs = df.price_class.eq("x10")
    units[packs] = units[packs] * 10
    fix[packs] = "quantity in packs of 10 (price 10x, invoice balances); units x10"
    inflated = (df.price_class.eq("ok") & df.units.gt(0)
                & (df.invoice_ratio.between(0.0099, 0.0101) | df.invoice_ratio.between(0.099, 0.101)))
    units[inflated] = (df.revenue / df.price)[inflated].round()
    fix[inflated] = "quantity typed 10x or 100x; used revenue / price"
    missing = df.units.isna()
    implied = df.revenue / df.price.where(df.price > 0)
    recover = missing & implied.ge(0) & (implied - implied.round()).abs().lt(1e-6)
    units[recover] = implied[recover].round()
    fix[recover] = "missing quantity; recovered as revenue / price"
    zero = missing & df.price.eq(0) & df.revenue.eq(0)
    units[zero] = 0
    fix[zero] = "missing quantity with zero price and revenue; zero order"
    df["units_clean"] = units
    df["unit_fix"] = fix

    # Prices and revenue (rule 4). Off-scale or missing prices take the SKU's list price for the
    # period; revenue is recomputed as clean units x clean price wherever it changes.
    use_list = ~df.price_class.eq("ok") & df.ref_price.notna()
    df["price_clean"] = df.price.where(~use_list, df.ref_price)
    df["price_fix"] = np.select(
        [df.price_class.eq("x100"), df.price_class.eq("x10"), df.price_class.eq("x0.89"),
         df.price_class.eq("zero") & df.units_clean.gt(0)],
        ["price in cents; divided by 100", "price per pack of 10; divided by 10",
         "price in euros; replaced by the USD list price", "price missing; SKU list price for the period"], "")
    df["revenue_clean"] = (df.units_clean * df.price_clean).round(2)
    changed = df.revenue_clean.notna() & (df.revenue.isna() | (df.revenue_clean - df.revenue).abs().gt(0.011))
    df["revenue_fix"] = np.where(changed, np.select(
        [df.price_class.eq("x0.89"), df.price_class.eq("x100"), df.price_class.eq("zero"), neg,
         df.invoice_ratio.between(9.9, 10.1)],
        ["euro invoice converted to USD", "recomputed with the corrected price", "recomputed with the list price",
         "sign flipped with the quantity", "revenue was 10x too large"], "revenue typo; recomputed"), "")

    # Blank regions: infer when exactly one region fits the SKU, customer, channel and month.
    known = df[df.region.notna()]
    present = set(zip(known.month, known.sku, known.region))
    info = known.groupby(["sku", "region"]).agg(customers=("customer", set), channels=("channel", set),
                                                start=("month", "min"), end=("month", "max"))
    regions = sorted(known.region.unique())
    inferred = {}
    for row in df[df.region.isna()].itertuples():
        fits = [r for r in regions
                if (row.sku, r) in info.index and (row.month, row.sku, r) not in present
                and row.customer in info.at[(row.sku, r), "customers"]
                and row.channel in info.at[(row.sku, r), "channels"]
                and info.at[(row.sku, r), "start"] <= row.month <= info.at[(row.sku, r), "end"]]
        if len(fits) == 1:
            inferred[row.Index] = fits[0]
    df["region_fix"] = ""
    if inferred:
        idx = list(inferred)
        df.loc[idx, "region"] = pd.Series(inferred)
        df.loc[idx, "region_fix"] = "blank region inferred from SKU, customer, channel and month"
    df = df[df.region.notna()].copy()
    if df.duplicated(KEY).any():
        raise ValueError("cleaned history has repeated month-SKU-region keys")

    # Rule 7: unconstrained demand from the stockout ledger.
    led = ledger.rename(columns={"SKU_ID": "sku", "Region": "region"})
    led["month"] = pd.PeriodIndex(led.Date, freq="M")
    led_cols = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "Reason"]
    df = df.merge(led[KEY + led_cols], on=KEY, how="outer")
    carried = (led.loc[led.Backordered_Units.gt(0), KEY + ["Backordered_Units"]]
               .rename(columns={"Backordered_Units": "backorder_in"}))
    carried["month"] = carried.month + 1
    df = df.merge(carried, on=KEY, how="left")
    in_ledger = df.Requested_Units.notna()
    remainder = df.units_clean - df.backorder_in
    carry = ~in_ledger & df.backorder_in.notna() & df.units_clean.notna()
    demand = df.units_clean.copy()
    demand[in_ledger] = df.Requested_Units[in_ledger]
    demand[carry] = remainder[carry].where(remainder[carry].ge(0))
    df["demand"] = demand
    df["demand_src"] = np.select(
        [in_ledger & df.Record_ID.isna(), in_ledger, carry & remainder.lt(0), carry, df.units_clean.notna()],
        ["ledger requested (no ERP row)", "ledger requested", "ambiguous: shipment below carried-in backorder",
         "shipment minus carried-in backorder", "shipment"], "unknown")
    close = (df.month + 1).dt.to_timestamp() + pd.Timedelta(days=2)
    df["available"] = pd.to_datetime(df.Load_Timestamp).where(~in_ledger, close)

    df["family"] = df.sku.map(master.Product_Family)
    df["powertrain"] = df.sku.map(master.Powertrain_Application)
    df["sku_description"] = df.sku.map(master.SKU_Description)
    # Each family belongs to one business unit; PMP-004's master entry is the one exception (an error).
    family_bu = master.groupby("Product_Family").Business_Unit.agg(lambda s: s.mode().iloc[0])
    df["business_unit"] = df.family.map(family_bu)
    # Electrical Assemblies shipments during the chip shortage without a ledger row run at 0.73x
    # normal: they are constrained too, so models treat their true demand as unknown.
    df["shortage_unreported"] = (df.family.eq("Electrical Assemblies") & df.demand_src.eq("shipment")
                                 & df.month.between(*SHORTAGE))
    df = df[df.month.between(FIRST, LAST)].sort_values(["sku", "region", "month"]).reset_index(drop=True)
    for col in ("customer", "channel"):
        df[col] = df.groupby(["sku", "region"])[col].transform(lambda s: s.ffill().bfill())
    for col in ("date_nonstandard", "year_month_conflict"):
        df[col] = df[col].eq(True)
    for col in ("date_fix", "unit_fix", "region_fix", "price_fix", "revenue_fix"):
        df[col] = df[col].fillna("")
    keep = ["month", "sku", "region", "family", "business_unit", "sku_description", "powertrain", "channel",
            "customer", "demand", "demand_src", "units_clean", "units_raw", "unit_fix", "price", "revenue",
            "price_clean", "price_fix", "revenue_clean", "revenue_fix", "ref_price", "price_class", "invoice_ratio",
            "region_fix", "date_fix", "date_nonstandard", "year_month_conflict", "shortage_unreported",
            "Record_ID", "available",
            "Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units", "backorder_in", "Reason"]
    return df[keep]

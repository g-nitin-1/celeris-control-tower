"""Reproduce the 19-month historical demand comparison in analysis.html.

Run python3 demand_benchmark.py, or supply the directory containing the CSVs.
Requires pandas and NumPy. The script reads the source files and prints scores.
"""

import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["month", "sku", "region"]
PAIR = ["sku", "region"]
FIRST = pd.Period("2019-01", freq="M")
LAST = pd.Period("2026-10", freq="M")
ORIGINS = ["2022-01", "2023-08", "2025-03"]
HORIZON = 19
FORMATS = ("%Y-%m", "%Y/%m", "%m-%Y", "%m/%Y", "%b %Y", "%b-%Y", "%Y-%m-%d")
REGIONS = {
    "northamerica": "North America", "namerica": "North America", "na": "North America",
    "europe": "Europe", "eu": "Europe", "india": "India",
    "asiapacific": "Asia Pacific", "apac": "Asia Pacific",
    "latinamerica": "Latin America", "latam": "Latin America",
    "middleeastafrica": "Middle East & Africa", "middleeastandafrica": "Middle East & Africa",
    "mea": "Middle East & Africa",
}


def delivery_month(value):
    for fmt in FORMATS:
        try:
            return pd.Period(datetime.strptime(value, fmt), freq="M")
        except ValueError:
            continue
    raise ValueError(f"Unrecognized delivery month {value!r}")


def product_id(value):
    match = re.fullmatch(r"([A-Z]{3})[-_ ]?(\d{1,3})", value.strip().upper())
    if match:
        return f"{match[1]}-{int(match[2]):03d}"
    return None


def demand_history(directory):
    columns = ["Record_ID", "Load_Timestamp", "Date", "SKU_ID", "Region",
               "Units_Sold", "Unit_Price_USD", "Revenue_USD"]
    raw = pd.read_csv(directory / "train.csv", usecols=columns, dtype=str, keep_default_na=False)
    latest = raw.sort_values("Load_Timestamp", kind="stable").drop_duplicates("Record_ID", keep="last").copy()
    latest["month"] = latest.Date.map({s: delivery_month(s) for s in latest.Date.unique()})
    latest["sku"] = latest.SKU_ID.map({s: product_id(s) for s in latest.SKU_ID.unique()})
    latest["region"] = latest.Region.map({s: REGIONS.get(re.sub("[^a-z]", "", s.lower())) for s in latest.Region.unique()})
    latest = latest.loc[latest.month.between(FIRST, LAST)].dropna(subset=KEY).copy()
    latest["available"] = pd.to_datetime(latest.Load_Timestamp)
    units = pd.to_numeric(latest.Units_Sold.str.replace(",", "", regex=False), errors="coerce")
    price = pd.to_numeric(latest.Unit_Price_USD, errors="coerce")
    revenue = pd.to_numeric(latest.Revenue_USD, errors="coerce")
    consistent = units.ge(0) & price.gt(0) & (revenue - units * price).abs().le(.011)
    recorded_zero = units.eq(0) & revenue.eq(0)
    implied = (revenue / price.where(price.gt(0))).round()
    recoverable = units.isna() & revenue.ge(0) & (revenue - implied * price).abs().le(.011)
    latest["shipped"] = units.where(consistent | recorded_zero).mask(recoverable, implied)

    ledger = pd.read_csv(directory / "inventory_stockouts.csv")
    ledger = ledger.rename(columns={"SKU_ID": "sku", "Region": "region"})
    ledger["month"] = pd.PeriodIndex(ledger.Date, freq="M")
    history = latest[KEY + ["shipped", "available"]].merge(
        ledger[KEY + ["Requested_Units"]], how="outer", on=KEY, validate="one_to_one")
    backlog = ledger.loc[ledger.Backordered_Units.gt(0), KEY + ["Backordered_Units"]].copy()
    backlog["month"] += 1
    history = history.merge(backlog, how="left", on=KEY, validate="one_to_one")
    current = history.shipped - history.Backordered_Units.fillna(0)
    history["demand"] = history.Requested_Units.combine_first(current.where(current.ge(0)))
    # The ledger has no publication timestamp. Assume it was available at the monthly close.
    close = (history.month + 1).dt.to_timestamp() + pd.Timedelta(days=2)
    history["available"] = history.available.where(history.Requested_Units.isna(), close)
    return history[KEY + ["demand", "available"]]


def column_means(values):
    counts = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values, axis=0), counts,
                     out=np.full(values.shape[1], np.nan), where=counts > 0)


def recent_level(training, pairs, families):
    # A new series borrows a recent level from series in the same family and region.
    level = pd.Series(column_means(training[-12:]), index=pairs)
    family = pairs.get_level_values("sku").map(families)
    region = pairs.get_level_values("region")
    peers = level.groupby([family, region]).transform("mean")
    family_mean = level.groupby(family).transform("mean")
    history_mean = pd.Series(column_means(training), index=pairs)
    return level.fillna(history_mean).fillna(peers).fillna(family_mean).fillna(level.mean()).to_numpy()


def order_phases(training):
    """Estimate on- and off-cycle units using only the last 24 calendar months."""
    window = training[-24:]
    positions = np.arange(len(training) - len(window), len(training))
    valid = np.isfinite(window)
    observed = valid.sum(axis=0)
    positive = (window > 0).sum(axis=0)
    cycle = np.zeros(window.shape[1], dtype=int)
    phase = np.zeros_like(cycle)
    on = np.full(len(cycle), np.nan)
    off = np.full(len(cycle), np.nan)
    for period in (2, 3, 6):
        for slot in range(period):
            active = positions % period == slot
            count_on = valid[active].sum(axis=0)
            orders_on = (window[active] > 0).sum(axis=0)
            count_off = observed - count_on
            include = ((cycle == 0) & (observed >= 18) & (count_on >= 3) & (orders_on >= 3)
                       & (orders_on >= .7 * count_on) & (count_off > 0)
                       & (positive - orders_on <= .15 * count_off))
            cycle[include] = period
            phase[include] = slot
            on[include] = column_means(window[active])[include]
            off[include] = column_means(window[~active])[include]
    return cycle, phase, on, off


def compare(directory):
    history = demand_history(directory)
    families = pd.read_csv(directory / "sku_master.csv").set_index("SKU_ID").Product_Family
    months = pd.period_range(FIRST, LAST, freq="M")
    truth = history.pivot(index="month", columns=PAIR, values="demand").reindex(months)
    totals = []
    for origin in ORIGINS:
        cut = months.get_loc(pd.Period(origin, freq="M"))
        freeze = (months[cut] + 1).to_timestamp() + pd.Timedelta(days=3)
        available = history.loc[history.month.le(months[cut]) & history.available.lt(freeze)]
        training = available.pivot(index="month", columns=PAIR, values="demand").reindex(
            index=months[:cut + 1], columns=truth.columns).to_numpy(dtype=float)
        level = recent_level(training, truth.columns, families)
        cycle, phase, on, off = order_phases(training)
        for horizon in range(1, HORIZON + 1):
            target = cut + horizon
            anchor = cut - ((cut - target) % 12)
            last_season = training[anchor]
            seasonal_naive = np.where(np.isfinite(last_season), last_season, level)
            seasons = training[[i for i in (anchor, anchor - 12, anchor - 24) if i >= 0]]
            blend = (level + np.nansum(seasons, axis=0)) / (1 + np.isfinite(seasons).sum(axis=0))
            phase_level = np.where(target % np.maximum(cycle, 1) == phase, on, off)
            methods = {"Trailing 12 months": level, "Seasonal naïve": seasonal_naive,
                       "Seasonal blend": blend,
                       "Seasonal blend + order cycle": np.where(cycle > 0, phase_level, blend)}
            actual = truth.iloc[target].to_numpy(dtype=float)
            scored = np.isfinite(actual)
            for method, forecast in methods.items():
                estimate = np.rint(np.maximum(0, forecast[scored]))
                if not np.isfinite(estimate).all():
                    raise ValueError(f"Missing forecast for {method}, {origin}, horizon {horizon}")
                error = estimate - actual[scored]
                totals.append((origin, horizon, method, scored.sum(), actual[scored].sum(),
                               np.abs(error).sum(), error.sum()))
    print(f"Historical target proxy: {history.demand.count():,} usable SKU-region-months")
    return pd.DataFrame(totals, columns=["origin", "horizon", "method", "rows", "actual",
                                         "absolute_error", "signed_error"])


def scores(results, groups):
    table = results.groupby(groups)[["rows", "actual", "absolute_error", "signed_error"]].sum()
    table["WAPE_pct"] = 100 * table.absolute_error / table.actual
    table["bias_pct"] = 100 * table.signed_error / table.actual
    return table[["rows", "WAPE_pct", "bias_pct"]].round(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", help="Directory containing the extracted CSVs")
    args = parser.parse_args()
    directory = args.directory
    if directory is None:
        inputs = list(Path(__file__).resolve().parent.glob("*/student_data/train.csv"))
        if len(inputs) != 1:
            parser.error("Supply the directory containing train.csv and inventory_stockouts.csv.")
        directory = inputs[0].parent
    results = compare(directory)
    print(scores(results, ["method"]).to_string())
    print()
    print(scores(results, ["origin", "method"]).to_string())

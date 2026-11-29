"""Final forecast for every test.csv row: November 2026 - May 2028.

P50 is the backtested blend of LightGBM and the order-cycle method (weights by ordering
cadence), trained
on all 94 months. P10/P90 come from LightGBM quantile models. Business rules then
adjust specific rows; every parameter is estimated from the history here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, classical, gbm, macro
from .data import FIRST, LAST

HORIZON = 19
LOST_ACCOUNT_ZERO_MONTHS = 10
SHUTDOWN = {"customer": "Orion Driveline", "region": "North America", "months": ("2027-07", "2027-08")}
ANALOG = {"customer": "Nexon Motor Group", "region": "Europe", "months": ("2023-10", "2023-11")}


def _matched_yoy(panel, mask, months):
    cur = panel[mask & panel.month.astype(str).isin(months)][["sku", "region", "month", "demand"]].dropna()
    prev = (panel[["sku", "region", "month", "demand"]].dropna()
            .assign(month=lambda d: d.month + 12).rename(columns={"demand": "prev"}))
    j = cur.merge(prev, on=["sku", "region", "month"])
    return j.demand.sum() / j.prev.sum()


def shutdown_factor(panel):
    """Demand during the Nexon Europe strike relative to its own trend: the strike months'
    year-on-year ratio divided by that of the four months either side."""
    mask = (panel.customer == ANALOG["customer"]) & (panel.region == ANALOG["region"])
    start, end = (pd.Period(m, "M") for m in ANALOG["months"])
    around = [str(start - i) for i in range(1, 5)] + [str(end + i) for i in range(1, 5)]
    return _matched_yoy(panel, mask, list(ANALOG["months"])) / _matched_yoy(panel, mask, around)


def predecessor_base(actual, forecast, launch, origin):
    """A predecessor's mean monthly demand over the 12 months before its successor launches:
    recorded demand up to the origin, its forecast after that. The forecast and the backtest
    both use this, so the backtest scores the rule as the forecast applies it."""
    span = pd.period_range(launch - 12, launch - 1, freq="M")
    values = list(actual.reindex([t for t in span if t <= origin])) + [forecast.get(str(t), np.nan) for t in span if t > origin]
    return pd.Series(values, dtype=float).mean()


def succession_profile(panel, master, max_k=18, plateau_from=5, until=LAST):
    """From successions completed by 'until': successor demand and predecessor fade by month
    since launch, both relative to the predecessor's level in the 12 months before launch.
    Returns None when no succession had completed by then."""
    months = pd.period_range(FIRST, until, freq="M")
    piv = panel[panel.month <= until].pivot(index="month", columns=["sku", "region"], values="demand").reindex(months)
    ramp, fade = [], []
    for succ, rec in master[master.Replaces_SKU != ""].iterrows():
        pred = rec.Replaces_SKU
        if not master.at[pred, "EOL_Date"]:
            continue
        launch, eol = pd.Period(rec.Launch_Date, "M"), pd.Period(master.at[pred, "EOL_Date"], "M")
        if eol > until:
            continue
        for region in sorted(set(panel.region[panel.sku == succ])):
            if (pred, region) not in piv.columns:
                continue
            base = piv[(pred, region)].loc[launch - 12: launch - 1].mean()
            if not base > 0:
                continue
            for k in range(max_k):
                t = launch + k
                if t > until:
                    break
                ramp.append((k, piv[(succ, region)].get(t, np.nan) / base))
                if t <= eol:
                    fade.append((k, piv[(pred, region)].get(t, np.nan) / base))
    ramp = pd.DataFrame(ramp, columns=["k", "ratio"]).dropna()
    fade = pd.DataFrame(fade, columns=["k", "ratio"]).dropna()
    if ramp.empty:
        return None
    plateau = float(ramp[ramp.k >= plateau_from].ratio.median())
    early = ramp[ramp.k < plateau_from].groupby("k").ratio.median().cummax().clip(upper=plateau)
    curve = [float(early.get(k, plateau)) for k in range(plateau_from)]
    rel = ramp.ratio / ramp.k.map(lambda k: curve[k] if k < plateau_from else plateau)
    return {"ramp": [round(v, 3) for v in curve], "plateau": round(plateau, 3),
            "fade": [round(float(v), 3) for v in fade.groupby("k").ratio.median()],
            "p10_multiplier": round(float(rel.quantile(0.1)), 3), "p90_multiplier": round(float(rel.quantile(0.9)), 3),
            "pairs": int(ramp.groupby(ramp.index // max_k).size().size)}


def _tag(out, mask, label):
    """Record a rule on the rows it changed, keeping earlier rules."""
    mask = np.asarray(mask, dtype=bool)
    prior = out.loc[mask, "rule"]
    out.loc[mask, "rule"] = np.where(prior.isin(["model", ""]), label, prior + "; " + label)


def build(panel, data_dir, threads=0):
    data_dir = Path(data_dir)
    master = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    events = pd.read_csv(data_dir / "events_calendar.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(data_dir / "test.csv", dtype=str, keep_default_na=False)
    months = pd.period_range(FIRST, LAST, freq="M")
    history = panel.pivot(index="month", columns=["sku", "region"], values="demand").reindex(months)
    # The model grid: every series with history, plus any test series without one (a new SKU, or a SKU
    # new to a region). The model forecasts those as the backtest does for series that had not started
    # by its origin; the succession rule then replaces launches that have a predecessor. In both, only
    # series with history count toward the level anchor.
    known = history.columns
    keys = pd.MultiIndex.from_arrays([test.SKU_ID, test.Region], names=["sku", "region"]).unique()
    new_series = keys.difference(known)
    pairs = known.append(new_series)
    history = history.reindex(columns=pairs)
    A = backtest.training_matrix(panel, months, pairs)

    # Model forecasts for every series in the grid.
    raw = classical.forecast(A, pairs, master.Product_Family, HORIZON)
    holidays = backtest._holiday_matrix(events, len(months) + 24)
    indicators = gbm.macro_inputs(macro.clean_macro(data_dir)[0])
    names, codes = backtest._series_codes(panel, pairs, master, LAST)
    q, n_train = gbm.fit_predict(A, HORIZON, codes, holidays, indicators, threads,
                                 exclude=backtest.training_exclusions(names, months))
    q = {k: q[k] for k in ("p50", "p10", "p90")}
    cycle = np.maximum(raw["order_cycle"], 0)
    p50 = backtest.blend(q["p50"], cycle, A)
    # Level anchor: only series with history, and only cells the rules will not zero (lost accounts,
    # months after end of life).
    include = backtest.anchor_cells(A, pairs, master, LAST, HORIZON, LOST_ACCOUNT_ZERO_MONTHS) & pairs.isin(known)[None, :]
    anchor = backtest.level_anchor(p50, cycle, include)
    p50 = p50 * anchor
    q = {k: v * anchor for k, v in q.items()}
    future = [LAST + h for h in range(1, HORIZON + 1)]
    grid = pd.DataFrame({
        "Date": np.repeat([str(t) for t in future], len(pairs)),
        "SKU_ID": np.tile(pairs.get_level_values("sku"), HORIZON),
        "Region": np.tile(pairs.get_level_values("region"), HORIZON),
        "lightgbm": (q["p50"] / anchor).ravel(), "order_cycle": cycle.ravel(),
        "P10": np.minimum(q["p10"], p50).ravel(), "P50": p50.ravel(), "P90": np.maximum(q["p90"], p50).ravel(),
    })
    out = test.merge(grid, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    out["rule"] = np.where(out.P50.notna(), "model", "")
    month = pd.PeriodIndex(out.Date, freq="M")

    # Rule: lost accounts. A series whose last 10+ known months are all zero stays at zero.
    pos = A > 0
    last_pos = np.where(pos.any(0), len(A) - 1 - np.argmax(pos[::-1], axis=0), -1)
    zero_run = pd.Series(((A == 0) & (np.arange(len(A))[:, None] > last_pos)).sum(0), index=pairs)
    lost = set(zero_run.index[zero_run >= LOST_ACCOUNT_ZERO_MONTHS])
    is_lost = pd.Series([k in lost for k in zip(out.SKU_ID, out.Region)], index=out.index)
    out.loc[is_lost, ["P10", "P50", "P90"]] = 0
    _tag(out, is_lost, f"lost account: last {LOST_ACCOUNT_ZERO_MONTHS}+ months without orders")

    # Rule: planned launches take over from their predecessors.
    profile = succession_profile(panel, master)
    recent = A[-36:]
    level = classical.column_means(recent)
    norm = recent / np.where(level > 0, level, np.nan)
    moy = np.array([(LAST - 35 + i).month for i in range(36)])
    regions = pairs.get_level_values("region")
    season = {(r, mth): np.nanmean(norm[moy == mth][:, regions == r]) for r in set(regions) for mth in range(1, 13)}
    season = {(r, mth): v / np.mean([season[(r, x)] for x in range(1, 13)]) for (r, mth), v in season.items()}
    for succ, rec in master[(master.Lifecycle_Status == "Planned Launch") & (master.Replaces_SKU != "")].iterrows():
        pred, launch = rec.Replaces_SKU, pd.Period(rec.Launch_Date, "M")
        eol = pd.Period(master.at[pred, "EOL_Date"], "M") if master.at[pred, "EOL_Date"] else None
        for region in sorted(set(out.Region[out.SKU_ID == succ])):
            if (pred, region) not in known:
                continue  # no regional history for the predecessor: keep the model forecast, as the backtest does
            fc = out[(out.SKU_ID == pred) & (out.Region == region)].set_index("Date").P50
            base = predecessor_base(history[(pred, region)], fc, launch, LAST)
            if not np.isfinite(base):
                continue
            rows = out.index[(out.SKU_ID == succ) & (out.Region == region)]
            k = np.array([(m - launch).n for m in month[rows]])
            ramp = np.array([profile["ramp"][i] if i < len(profile["ramp"]) else profile["plateau"] for i in k])
            sea = np.array([season[(region, m.month)] for m in month[rows]])
            out.loc[rows, "P50"] = ramp * base * sea
            out.loc[rows, "P10"] = out.loc[rows, "P50"] * profile["p10_multiplier"]
            out.loc[rows, "P90"] = out.loc[rows, "P50"] * profile["p90_multiplier"]
            _tag(out, out.index.isin(rows), f"new SKU: launch ramp x {pred} level ({base:.1f}/month)")
            if eol is not None:
                over = out.index[(out.SKU_ID == pred) & (out.Region == region) & (month >= launch) & (month <= eol)]
                kk = np.array([(m - launch).n for m in month[over]])
                f = np.array([profile["fade"][min(i, len(profile["fade"]) - 1)] for i in kk])
                out.loc[over, ["P10", "P50", "P90"]] = out.loc[over, ["P10", "P50", "P90"]].mul(f, axis=0)
                _tag(out, out.index.isin(over), f"phase-out: {succ} launched")

    # A series without history that no rule replaced keeps the model's forecast; flag it for planners.
    fresh = set(new_series)
    is_new = pd.Series([k in fresh for k in zip(out.SKU_ID, out.Region)], index=out.index)
    _tag(out, is_new & out.rule.isin(["model", ""]), "new series without history: model forecast")

    # Rule 5: nothing after end of life.
    eol_month = out.SKU_ID.map(master.EOL_Date)
    after = (eol_month != "") & (out.Date > eol_month)
    out.loc[after, ["P10", "P50", "P90"]] = 0
    _tag(out, after, "after end of life")

    # Rule: planned customer shutdown, sized from the Nexon strike.
    factor = shutdown_factor(panel)
    shut = ((out.Customer_Name == SHUTDOWN["customer"]) & (out.Region == SHUTDOWN["region"])
            & out.Date.isin(SHUTDOWN["months"]) & out.P50.gt(0))
    out.loc[shut, ["P10", "P50", "P90"]] *= factor
    _tag(out, shut, f"customer shutdown x{factor:.2f} (Nexon strike analog)")

    for c in ("P10", "P50", "P90"):
        out[c] = np.rint(np.maximum(out[c].astype(float), 0)).astype(int)
    out["P10"] = np.minimum(out.P10, out.P50)
    out["P90"] = np.maximum(out.P90, out.P50)
    notes = {"training_rows_lightgbm": n_train, "lost_accounts": len(lost & set(zip(test.SKU_ID, test.Region))),
             "level_anchor_factor": round(anchor, 4),
             "succession_profile": profile, "shutdown_factor": round(float(factor), 3)}
    return out, notes


def check_submission(sub, test):
    """Raise if the file breaks the brief's format rules."""
    problems = []
    if list(sub.columns) != ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]:
        problems.append(f"columns {list(sub.columns)}")
    if len(sub) != len(test):
        problems.append(f"{len(sub)} rows, test has {len(test)}")
    elif not (sub[["Date", "SKU_ID", "Region"]].to_numpy() == test[["Date", "SKU_ID", "Region"]].to_numpy()).all():
        problems.append("keys differ from test.csv")
    v = sub.Units_Sold_Forecast
    if v.isna().any() or (v < 0).any() or not pd.api.types.is_integer_dtype(v):
        problems.append("forecasts must be whole numbers >= 0 with no blanks")
    if sub.duplicated(["Date", "SKU_ID", "Region"]).any():
        problems.append("repeated keys")
    if problems:
        raise ValueError("submission check failed: " + "; ".join(problems))


def write(out, notes, panel, data_dir, out_dir, label):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test = pd.read_csv(Path(data_dir) / "test.csv", dtype=str, keep_default_na=False)
    sub = out[["Date", "SKU_ID", "Region"]].assign(Units_Sold_Forecast=out.P50.astype(int))
    check_submission(sub, test)
    sub.to_csv(out_dir / "submission.csv", index=False)
    sub.to_csv(out_dir / f"submission_{label}.csv", index=False)
    detail = out[["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel",
                  "P10", "P50", "P90", "lightgbm", "order_cycle", "rule"]]
    detail.round({"lightgbm": 2, "order_cycle": 2}).to_csv(out_dir / f"forecast_detail_{label}.csv", index=False)
    (out_dir / f"forecast_notes_{label}.json").write_text(json.dumps(notes, indent=2))
    return sub

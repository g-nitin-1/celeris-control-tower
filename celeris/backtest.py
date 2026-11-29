"""Rolling-origin backtests.

Two sets of windows:

- official: 19-month windows that start in November, like the real forecast
  (Nov 2026-May 2028). These are the scores shown in the dashboard.
- personal: internal train/validation splits (75/19 and 78/16 months) for our
  own model decisions only. Never shown in the dashboard, report or slides.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import classical, gbm, macro
from .data import CHANNELS, CUSTOMERS, FIRST, LAST, REGIONS, build_panel


@dataclass(frozen=True)
class Window:
    name: str
    origin: str   # last month of training data
    horizon: int  # months forecast after the origin

    def describe(self):
        o = pd.Period(self.origin, "M")
        return {"name": self.name,
                "train": f"{FIRST}..{o} ({(o - FIRST).n + 1} months)",
                "validate": f"{o + 1}..{o + self.horizon} ({self.horizon} months)"}


WINDOW_SETS = {
    "official": (
        Window("Nov 2022–May 2024", "2022-10", 19),
        Window("Nov 2023–May 2025", "2023-10", 19),
        Window("Nov 2024–May 2026", "2024-10", 19),
    ),
    "personal": (
        Window("75/19 split", "2025-03", 19),
        Window("78/16 split", "2025-06", 16),
    ),
}
OUTPUT_DIRS = {"official": "backtest", "personal": "personal_backtest"}
METHODS = {
    "croston": "Croston",
    "sba": "SBA (Syntetos-Boylan)",
    "tsb": "TSB (Teunter-Syntetos-Babai)",
    "trailing12": "Trailing 12 months",
    "seasonal_naive": "Seasonal naïve",
    "seasonal_blend": "Seasonal blend",
    "order_cycle": "Seasonal blend + order cycle",
    "lgbm": "LightGBM (global, L1 + Tweedie average)",
    "blend_unanchored": "Blend before level anchor",
    "blend": "Blend, level-anchored (before business rules)",
    "blend_rules": "Submitted model (with business rules)",
}
# Target months (Apr 2025 - Oct 2026) of the internal splits used to choose the model design and
# blend weights; reported per window so the independent window can be read on its own.
SELECTION_MONTHS = tuple(str(m) for m in pd.period_range("2025-04", "2026-10", freq="M"))
# LightGBM share of the blend by ordering cadence, chosen on the personal splits (22 Nov).
BLEND_WEIGHTS = {"irregular": 1.0, "monthly": 0.8, "periodic": 0.3}
BUCKETS = pd.CategoricalDtype(["1–3", "4–6", "7–12", "13–19"], ordered=True)
REGION_NAMES = sorted(set(REGIONS.values()))
CHANNEL_NAMES = sorted(set(CHANNELS.values()))
POWERTRAINS = ["EV", "ICE", "Universal"]
POOLED = "All windows (pooled)"
PERSONAL_README = """INTERNAL BACKTEST - NOT FOR THE DASHBOARD, REPORT OR SLIDES

75/19 split: train Jan 2019-Mar 2025 (75 months), validate Apr 2025-Oct 2026 (19 months).
78/16 split: train Jan 2019-Jun 2025 (78 months), validate Jul 2025-Oct 2026 (16 months).
Used only for our own model decisions. The dashboard reads outputs/backtest/ only.
"""


# One-off events whose months the model should not learn from as normal demand (analysis.txt,
# "Real events"). Each entry: months, and which series (None = all).
TRAINING_EXCLUSIONS = (
    {"why": "buying ahead of the 9% price rise (EV-030/EV-031)", "months": ("2022-12", "2023-01", "2023-02"), "scope": None},
    {"why": "Nexon Motor Group strike, Europe (EV-038)", "months": ("2023-10", "2023-11"),
     "scope": {"customer": ["Nexon Motor Group"], "region": ["Europe"]}},
    {"why": "Red Sea delays and catch-up, Export to Europe and MEA (EV-039)",
     "months": ("2024-01", "2024-02", "2024-03", "2024-04", "2024-05"),
     "scope": {"channel": ["Export"], "region": ["Europe", "Middle East & Africa"]}},
)


def training_exclusions(names, months):
    """Boolean matrix (months x series): target cells the model does not learn from."""
    out = np.zeros((len(months), len(names)), dtype=bool)
    index = {str(m): i for i, m in enumerate(months)}
    for event in TRAINING_EXCLUSIONS:
        series = np.ones(len(names), dtype=bool)
        for col, allowed in (event["scope"] or {}).items():
            series &= names[col].isin(allowed).to_numpy()
        for m in event["months"]:
            if m in index:
                out[index[m]] |= series
    return out


def training_matrix(rows, months, pairs):
    """Demand matrix (months x series) for model training: unknown where demand is unknown,
    including shortage months whose shipments understate demand."""
    demand = rows.demand.where(~rows.shortage_unreported)
    return (rows.assign(demand=demand).pivot(index="month", columns=["sku", "region"], values="demand")
            .reindex(index=months, columns=pairs).to_numpy(dtype=float))


def cadence(training):
    """Ordering cadence of each series at the origin: periodic (every 2/3/6 months),
    monthly (orders in 90%+ of the last 12 known months) or irregular."""
    cycle = classical.order_phases(training)[0]
    recent = training[-12:]
    known = np.isfinite(recent).sum(0)
    rate = np.where(known > 0, ((recent > 0) & np.isfinite(recent)).sum(0) / np.maximum(known, 1), 0)
    return np.select([cycle > 0, rate >= 0.9], ["periodic", "monthly"], "irregular")


def blend(lgbm, order_cycle, training):
    w = pd.Series(cadence(training)).map(BLEND_WEIGHTS).to_numpy()[None, :]
    return w * lgbm + (1 - w) * np.maximum(order_cycle, 0)


def anchor_cells(A, pairs, master, origin, horizon, lost_after=10):
    """Cells that count toward the level anchor: not before a SKU's launch, not after its end of
    life, and not in a series whose last lost_after+ known months are all zero (a lost account).
    Launch and end-of-life months come from the product master; the rules zero these cells."""
    sku = pd.Series(pairs.get_level_values("sku"))
    eol = sku.map(master.EOL_Date).to_numpy()
    launch = sku.map(master.Launch_Date).to_numpy()
    months = np.array([str(origin + h) for h in range(1, horizon + 1)])
    after_eol = (eol[None, :] != "") & (months[:, None] > eol[None, :])
    before_launch = (launch[None, :] != "") & (months[:, None] < launch[None, :])
    pos = A > 0
    last_pos = np.where(pos.any(0), len(A) - 1 - np.argmax(pos[::-1], axis=0), -1)
    lost = ((A == 0) & (np.arange(len(A))[:, None] > last_pos)).sum(0) >= lost_after
    return ~after_eol & ~before_launch & ~lost[None, :]


def level_anchor(forecast, order_cycle, include=None):
    """One factor that sets the forecast's total over the whole horizon to the order-cycle total.
    LightGBM carries its training period's trend forward; the order-cycle method does not, so its
    total is the less biased level. include marks the cells that count (e.g. not zeroed by rules)."""
    keep = np.ones_like(forecast, dtype=bool) if include is None else include
    total = forecast[keep].sum()
    return float(np.maximum(order_cycle, 0)[keep].sum() / total) if total > 0 else 1.0


def _series_codes(panel, pairs, master, origin):
    """Series attributes as known at the origin, as names and as integer codes. A series with
    no record by the origin has no known customer or channel (code -1), so no later record
    leaks into a backtest."""
    ordered = panel.sort_values("month")
    attrs = ordered[ordered.month <= origin].groupby(["sku", "region"])[["customer", "channel"]].last().reindex(pairs)
    sku = pairs.get_level_values("sku")
    vocab = {"region": REGION_NAMES, "family": sorted(master.Product_Family.unique()),
             "channel": CHANNEL_NAMES, "customer": list(CUSTOMERS), "powertrain": POWERTRAINS}
    names = pd.DataFrame({
        "region": np.asarray(pairs.get_level_values("region"), dtype=object),
        "family": np.asarray(sku.map(master.Product_Family), dtype=object),
        "channel": attrs.channel.to_numpy(dtype=object),
        "customer": attrs.customer.to_numpy(dtype=object),
        "powertrain": np.asarray(sku.map(master.Powertrain_Application), dtype=object),
    })
    codes = pd.DataFrame({k: pd.Categorical(names[k], categories=v).codes.astype(int) for k, v in vocab.items()})
    return names, codes


def _holiday_matrix(events, n_months):
    """Holiday days per region and month (Lunar New Year, Ramadan), known in advance."""
    mat = np.zeros((len(REGION_NAMES), n_months))
    rows = events[(events.Event_Type == "Holiday") & (events.Start_Date.str.len() == 10)]
    for r in rows.itertuples():
        if r.Scope_Value in REGION_NAMES:
            for day in pd.date_range(r.Start_Date, r.End_Date):
                t = (pd.Period(day, "M") - FIRST).n
                if 0 <= t < n_months:
                    mat[REGION_NAMES.index(r.Scope_Value), t] += 1
    return mat


def apply_rules(p50, q, A, pairs, master, panel, origin, horizon, lost_after=10):
    """The production business rules at a past origin, using only information available then:
    zero after a SKU's end-of-life month, zero for lost accounts (lost_after+ trailing months
    without orders), and product succession (successor ramps up from its predecessor's level,
    predecessor fades while both sell, both from successions completed by the origin).
    Rules run in the production order (lost accounts, succession, end of life). Returns adjusted
    P50, adjusted quantiles and the name of the last rule that changed each cell ("" for none)."""
    from .forecast import predecessor_base, succession_profile
    F = p50.copy()
    Q = {k: v.copy() for k, v in q.items()}
    rule = np.full(F.shape, "", dtype=object)
    months = [origin + h for h in range(1, horizon + 1)]
    mstr = np.array([str(m) for m in months])
    sku = pd.Series(pairs.get_level_values("sku"))
    regions = np.asarray(pairs.get_level_values("region"))
    pos = A > 0
    last_pos = np.where(pos.any(0), len(A) - 1 - np.argmax(pos[::-1], axis=0), -1)
    lost = ((A == 0) & (np.arange(len(A))[:, None] > last_pos)).sum(0) >= lost_after
    F[:, lost] = 0
    for k in Q:
        Q[k][:, lost] = 0
    rule[:, lost] = "lost account"
    prof = succession_profile(panel, master, until=origin)
    if prof:
        col = {k: j for j, k in enumerate(zip(sku, regions))}
        hist = panel[panel.month <= origin].pivot(index="month", columns=["sku", "region"], values="demand")
        recent = A[-36:]
        level = classical.column_means(recent)
        norm = recent / np.where(level > 0, level, np.nan)
        moy = np.array([(origin - (len(recent) - 1) + i).month for i in range(len(recent))])
        season = {}
        for r in set(regions):
            with np.errstate(all="ignore"):
                vals = np.array([np.nanmean(norm[moy == m][:, regions == r]) if np.isfinite(norm[moy == m][:, regions == r]).any()
                                 else np.nan for m in range(1, 13)])
                mean = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            for m in range(1, 13):
                s = vals[m - 1] / mean if np.isfinite(mean) and mean > 0 else np.nan
                season[(r, m)] = s if np.isfinite(s) else 1.0
        for succ, rec in master[master.Replaces_SKU != ""].iterrows():
            launch = pd.Period(rec.Launch_Date, "M")
            if not origin < launch <= origin + horizon:
                continue
            pred = rec.Replaces_SKU
            end = pd.Period(master.at[pred, "EOL_Date"], "M") if master.at[pred, "EOL_Date"] else None
            for r in sorted(set(regions)):
                js, jp = col.get((succ, r)), col.get((pred, r))
                if js is None or jp is None:
                    continue
                if (pred, r) not in hist.columns:
                    continue  # no regional history for the predecessor by the origin: keep the model forecast
                base = predecessor_base(hist[(pred, r)], {str(t): F[i, jp] for i, t in enumerate(months)}, launch, origin)
                if not np.isfinite(base):
                    continue
                for i, t in enumerate(months):
                    k = (t - launch).n
                    if k < 0:
                        continue
                    v = (prof["ramp"][k] if k < len(prof["ramp"]) else prof["plateau"]) * base * season.get((r, t.month), 1.0)
                    F[i, js], Q["p10"][i, js], Q["p90"][i, js] = v, v * prof["p10_multiplier"], v * prof["p90_multiplier"]
                    rule[i, js] = "new SKU ramp"
                    if end is not None and t <= end:
                        f = prof["fade"][min(k, len(prof["fade"]) - 1)]
                        F[i, jp] *= f
                        Q["p10"][i, jp] *= f
                        Q["p90"][i, jp] *= f
                        rule[i, jp] = "phase-out"
    eol = sku.map(master.EOL_Date).fillna("").to_numpy()
    after = (eol[None, :] != "") & (mstr[:, None] > eol[None, :])
    F[after] = 0
    for k in Q:
        Q[k][after] = 0
    rule[after] = "after end of life"
    return F, Q, rule


def run_window(panel, window, data_dir, use_gbm=True, threads=0):
    """Forecast one window with every method; return one row per scored SKU-region-month."""
    data_dir = Path(data_dir)
    master = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False).set_index("SKU_ID")
    events = pd.read_csv(data_dir / "events_calendar.csv", dtype=str, keep_default_na=False)
    months = pd.period_range(FIRST, LAST, freq="M")
    truth = panel.pivot(index="month", columns=["sku", "region"], values="demand").reindex(months)
    pairs = truth.columns
    origin = pd.Period(window.origin, "M")
    cut = months.get_loc(origin)
    # Train only on what the warehouse had loaded by the third day after the origin month: each
    # record's latest version loaded by then, cleaned afresh, so a later correction cannot hide it.
    freeze = (origin + 1).to_timestamp() + pd.Timedelta(days=3)
    known = build_panel(data_dir, as_of=freeze)
    seen = known[(known.month <= origin) & (known.available < freeze)]
    training = training_matrix(seen, months[: cut + 1], pairs)
    raw = classical.forecast(training, pairs, master.Product_Family, window.horizon)
    raw.update(classical.intermittent(training, pairs, master.Product_Family, window.horizon))
    names, codes = _series_codes(seen, pairs, master, origin)
    quantiles = {}
    if use_gbm:
        holidays = _holiday_matrix(events, len(months) + 24)
        indicators = gbm.macro_inputs(macro.clean_macro(data_dir)[0])
        preds, _ = gbm.fit_predict(training, window.horizon, codes, holidays, indicators, threads,
                                   exclude=training_exclusions(names, months[: cut + 1]))
        raw["lgbm"] = preds["p50"]
        raw["blend_unanchored"] = blend(preds["p50"], raw["order_cycle"], training)
        # As in the forecast, only series with a record by the origin count toward the level anchor.
        recorded = set(zip(seen.sku, seen.region))
        has_record = np.array([k in recorded for k in pairs])
        factor = level_anchor(raw["blend_unanchored"], raw["order_cycle"],
                              anchor_cells(training, pairs, master, origin, window.horizon) & has_record[None, :])
        print(f"{window.name}: level anchor {factor:.4f} over {int(has_record.sum())} series with a record by the origin", flush=True)
        raw["blend"] = raw["blend_unanchored"] * factor
        quantiles = {"p10": preds["p10"] * factor, "p90": preds["p90"] * factor}
        raw["blend_rules"], quantiles, rules = apply_rules(raw["blend"], quantiles, training, pairs, master, seen,
                                                           origin, window.horizon)
    targets = cut + np.arange(1, window.horizon + 1)
    actual = truth.to_numpy(dtype=float)[targets]
    hh, jj = np.nonzero(np.isfinite(actual))
    # Report labels (grouping the scores): the customer and channel recorded in the scored month.
    # The model saw only the attributes known at the origin.
    def recorded_in_month(col):
        return (panel.pivot(index="month", columns=["sku", "region"], values=col)
                .reindex(index=months, columns=pairs).to_numpy(dtype=object)[targets])
    customer, channel = recorded_in_month("customer"), recorded_in_month("channel")
    out = pd.DataFrame({
        "window": window.name, "origin": window.origin, "h": hh + 1,
        "month": months[targets[hh]].astype(str),
        "sku": pairs.get_level_values("sku")[jj], "region": pairs.get_level_values("region")[jj],
        "family": names.family.to_numpy()[jj], "channel": channel[hh, jj],
        "customer": customer[hh, jj], "cadence": cadence(training)[jj], "actual": actual[hh, jj],
    })
    for key, values in raw.items():
        out[key] = np.rint(np.maximum(values[hh, jj], 0))
    if quantiles:
        out["rule"] = rules[hh, jj]
        out["p10"] = np.minimum(np.rint(quantiles["p10"][hh, jj]), out.blend_rules)
        out["p90"] = np.maximum(np.rint(quantiles["p90"][hh, jj]), out.blend_rules)
    return out


def run_sets(kinds, panel, data_dir, out_root, use_gbm=True, jobs=0, log=print):
    """Run every window of the given sets in parallel and write their outputs."""
    import multiprocessing
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor
    start = time.time()
    work = [(kind, w) for kind in kinds for w in WINDOW_SETS[kind]]
    jobs = jobs or len(work)
    threads = max(1, (os.cpu_count() or 4) // jobs)
    results = {kind: [] for kind in kinds}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [(kind, w, pool.submit(run_window, panel, w, data_dir, use_gbm, threads)) for kind, w in work]
        for kind, w, future in futures:
            results[kind].append(future.result())
            log(f"  {kind:8s} {w.name:20s} done ({time.time() - start:.0f}s)")
    tables = {}
    for kind in kinds:
        out_dir = Path(out_root) / OUTPUT_DIRS[kind]
        _, tables[kind] = write_outputs(kind, results[kind], out_dir, use_gbm=use_gbm)
        log(summary(kind, tables[kind]))
        log(f"Wrote {out_dir}")
    return tables


def _groups(df, by):
    if not by:
        return [((), df)]
    return [(k if isinstance(k, tuple) else (k,), g) for k, g in df.groupby(by, sort=True, observed=True)]


def score(df, methods, by=()):
    rows = []
    for key, g in _groups(df, list(by)):
        actual = g.actual.to_numpy()
        for m in methods:
            err = g[m].to_numpy() - actual
            rows.append({**dict(zip(by, key)), "method": METHODS[m], "rows": len(g),
                         "actual_units": int(actual.sum()),
                         "WAPE_pct": round(100 * np.abs(err).sum() / actual.sum(), 2),
                         "bias_pct": round(100 * err.sum() / actual.sum(), 2)})
    return pd.DataFrame(rows)


def interval_score(df, by=()):
    rows = []
    for key, g in _groups(df, list(by)):
        inside = (g.actual >= g.p10) & (g.actual <= g.p90)
        rows.append({**dict(zip(by, key)), "rows": len(g),
                     "inside_P10_P90_pct": round(100 * inside.mean(), 1),
                     "below_P10_pct": round(100 * (g.actual < g.p10).mean(), 1),
                     "above_P90_pct": round(100 * (g.actual > g.p90).mean(), 1),
                     "width_pct_of_actual": round(100 * (g.p90 - g.p10).sum() / g.actual.sum(), 1)})
    return pd.DataFrame(rows)


def _protocol(kind, windows, use_gbm):
    p = {
        "set": kind,
        "windows": [w.describe() for w in windows],
        "truth": ("estimated unconstrained demand from the cleaned panel: the stockout ledger's requested units "
                  "where the ledger covers the month, otherwise the cleaned shipment minus any backorder carried in"),
        "training_data": ("rows loaded by the third day after the origin month, each record in its latest version loaded by "
                          "then; the cleaned history is rebuilt from those rows (ledger rows assumed known at the monthly close)"),
        "scored_rows": "every SKU-region-month in the window with known demand; all methods on identical rows",
        "WAPE": "100 x sum|forecast - actual| / sum actual",
        "bias": "100 x sum(forecast - actual) / sum actual",
        "rounding": "forecasts rounded to non-negative whole units before scoring",
        "metadata": "customer and channel as known at the origin; a series with no record by the origin has neither",
        "settings": ("model choices (features, settings, blend weights) were made on two internal splits whose target "
                     "months are Apr 2025 - Oct 2026 and then checked on these windows, so these windows are not "
                     "untouched; selection_overlap gives the target months each window shares with those splits"),
        "selection_overlap": {w.name: f"{sum(str(pd.Period(w.origin, 'M') + h) in SELECTION_MONTHS for h in range(1, w.horizon + 1))} of {w.horizon} target months"
                              for w in windows},
    }
    if use_gbm:
        p["lightgbm"] = {"training_origins": f"every {gbm.STEP} months within the {gbm.LOOKBACK} months before the origin",
                         "objective": "L1 on demand / recent level, weighted by recent level and by recency "
                                      f"(half-life {gbm.HALFLIFE} months)",
                         "macro_features": f"change in each indicator from the origin to {gbm.MACRO_LAGS} months before "
                                           "the target month (the macro file covers the forecast window; backtests use "
                                           "the recorded values, i.e. assume the macro path is known)",
                         "rounds": gbm.ROUNDS, "params": gbm.PARAMS}
        p["blend"] = (f"LightGBM share by ordering cadence {BLEND_WEIGHTS}, rest order-cycle forecast; then one "
                      "factor per window sets the blend's total over the horizon to the order-cycle total (level anchor). "
                      "P10/P90 are scaled by the same factor")
        p["unreported_shortage"] = "Electrical Assemblies shipments Mar 2021-Sep 2022 without a ledger row are unknown in training"
        p["training_exclusions"] = [e["why"] + ": " + ", ".join(e["months"]) for e in TRAINING_EXCLUSIONS]
        p["lightgbm"]["second_model"] = (f"Tweedie (power {gbm.TWEEDIE_POWER}) on raw demand; P50 = "
                                         f"{1 - gbm.TWEEDIE_SHARE:.1f} x L1 model + {gbm.TWEEDIE_SHARE:.1f} x Tweedie model")
        p["P10_P90"] = ("LightGBM quantile models (alpha 0.1 and 0.9), scaled by the level anchor, adjusted by the business "
                        "rules and widened where needed to contain the submitted forecast; coverage is after the rules")
        p["level_anchor"] = ("one factor per window: the order-cycle total over the blend total, counting only series with "
                             "a record by the origin and cells the rules do not zero, as in the forecast")
        p["business_rules"] = ("submitted model = level-anchored blend + the production rules, applied at each origin in "
                               "the production order with only data up to it: lost accounts (10+ trailing months without "
                               "orders) set to zero, successor ramp-up and predecessor phase-out for successions launching "
                               "in the window (profile from successions completed by the origin), zero after end of life. "
                               "The customer-shutdown rule is not scored: its only historical case, the Nexon strike in "
                               "Europe (Oct-Nov 2023), is the event its factor was measured on")
    if kind == "personal":
        p["note"] = ("Internal only: for our own model choices. Not for the dashboard, report or slides. "
                     "Model changes (macro features, recency weights, shortage handling) and the cadence blend "
                     "weights were chosen on these splits, so their scores here are optimistic.")
    return p


def write_outputs(kind, frames, out_dir, use_gbm=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.concat(frames, ignore_index=True)
    df["horizon_bucket"] = pd.cut(df.h, [0, 3, 6, 12, 19], labels=list(BUCKETS.categories)).astype(BUCKETS)
    methods = [m for m in METHODS if m in df]

    def table(by, intervals=False):
        run = (lambda d, b: interval_score(d, b)) if intervals else (lambda d, b: score(d, methods, b))
        t = run(df, ["window", *by])
        if kind == "official":
            pooled = run(df, by)
            pooled.insert(0, "window", POOLED)
            t = pd.concat([t, pooled], ignore_index=True)
        return t

    tables = {"metrics_by_window": table([]), "metrics_by_horizon": table(["horizon_bucket"]),
              "metrics_by_family": table(["family"]), "metrics_by_region": table(["region"]),
              "metrics_by_channel": table(["channel"])}
    if "p10" in df:
        tables["interval_coverage"] = table([], intervals=True)
        tables["interval_coverage_by_horizon"] = table(["horizon_bucket"], intervals=True)
    df.to_csv(out_dir / "predictions.csv.gz", index=False)
    for name, t in tables.items():
        t.to_csv(out_dir / f"{name}.csv", index=False)
    if kind == "personal":
        (out_dir / "README.txt").write_text(PERSONAL_README)
    windows = [w for w in WINDOW_SETS[kind] if w.name in set(df.window)]
    (out_dir / "protocol.json").write_text(json.dumps(_protocol(kind, windows, use_gbm), indent=2, ensure_ascii=False))
    return df, tables


def summary(kind, tables):
    t = tables["metrics_by_window"]
    order = [label for label in METHODS.values() if label in set(t.method)]
    cols = list(dict.fromkeys(t.window))
    cell = {(r.method, r.window): f"{r.WAPE_pct:6.2f} ({r.bias_pct:+5.1f})" for r in t.itertuples()}
    lines = [f"\n=== {kind}: WAPE % (bias %)",
             pd.DataFrame({c: [cell[(m, c)] for m in order] for c in cols}, index=order).to_string()]
    h = tables["metrics_by_horizon"]
    lines.append(f"\n--- {kind}: WAPE % by months ahead")
    for w in cols:
        sub = (h[h.window == w].pivot(index="method", columns="horizon_bucket", values="WAPE_pct")
               .reindex(index=order, columns=[b for b in BUCKETS.categories if b in set(h.horizon_bucket)]))
        lines.append(f"[{w}]\n{sub.to_string()}")
    if "interval_coverage" in tables:
        lines.append(f"\n--- {kind}: P10-P90 range (target: about 80% of actuals inside)")
        lines.append(tables["interval_coverage"].to_string(index=False))
    return "\n".join(lines)

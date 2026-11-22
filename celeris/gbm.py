"""Global LightGBM model: one model for every SKU-region series.

Training rows come from many past forecast origins inside the training period,
with the horizon as a feature. The target is demand divided by the series'
recent level, weighted by that level, so the L1 objective matches WAPE.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from .classical import column_means, order_phases
from .data import FIRST

CATEGORICAL = ["region", "family", "channel", "customer", "powertrain"]
FEATURES = ["h", "target_month", "lv6", "lv3", "lv24", "lvall", "s1", "s2", "s3", "order_rate", "age",
            "trailing_zeros", "cycle", "on_phase", "phase_level", "region_month_index", "log_scale",
            "holiday_days", *CATEGORICAL]
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=17, deterministic=True,
              force_row_wise=True)
ROUNDS = 600
LOOKBACK = 36      # training origins come from the 36 months before the forecast origin
STEP = 2           # ... every second month
MIN_HISTORY = 12   # first training origin needs a year of data
MAX_H = 19
QUANTILES = (0.1, 0.9)
HALFLIFE = 12      # training rows from older origins count half as much every 12 months
MACRO_LAGS = (1, 3)
TWEEDIE_SHARE = 0.5  # P50 = average of the L1 model (on demand / level) and a Tweedie model (on raw demand)
TWEEDIE_POWER = 1.2


def _calendar_month(t):
    return (FIRST.month - 1 + t) % 12 + 1


def _origin_state(A, o, region_code):
    tr = A[: o + 1]
    st = {f"lv{n}": column_means(tr[-n:]) for n in (3, 6, 12, 24)}
    st["lvall"] = column_means(tr)
    obs = np.isfinite(tr[-12:])
    n_obs = obs.sum(0)
    st["order_rate"] = np.where(n_obs > 0, ((tr[-12:] > 0) & obs).sum(0) / np.maximum(n_obs, 1), np.nan)
    seen = np.isfinite(tr)
    first = np.argmax(seen, axis=0).astype(float)
    first[~seen.any(0)] = np.nan
    st["age"] = o - first
    pos = tr > 0
    last_pos = np.where(pos.any(0), len(tr) - 1 - np.argmax(pos[::-1], axis=0), -1)
    st["trailing_zeros"] = ((tr == 0) & (np.arange(len(tr))[:, None] > last_pos)).sum(0).astype(float)
    st["cycle"], st["phase"], st["on"], st["off"] = order_phases(tr)
    recent = tr[-36:]
    base = column_means(recent)
    norm = recent / np.where(base > 0, base, np.nan)
    moy = _calendar_month(np.arange(o - len(recent) + 1, o + 1))
    index = np.full((region_code.max() + 1, 13), np.nan)
    for g in np.unique(region_code):
        sel = region_code == g
        for m in range(1, 13):
            block = norm[moy == m][:, sel]
            if np.isfinite(block).any():
                index[g, m] = np.nanmean(block)
    st["region_month_index"] = index
    return st


def macro_inputs(indicators):
    """Cleaned macro table (PeriodIndex from FIRST) -> arrays used for features."""
    from .macro import AS_IS, POINTS
    assert indicators.index[0] == FIRST
    return {"values": indicators.to_numpy(dtype=float), "names": list(indicators.columns),
            "pct": [c not in POINTS and c not in AS_IS for c in indicators.columns]}


def _macro_features(macro, o, t, n):
    """Change in each indicator from the origin month to L months before the target month.
    The macro file covers the forecast window, so these are known when forecasting."""
    out = {}
    X = macro["values"]
    for i, name in enumerate(macro["names"]):
        for lag in MACRO_LAGS:
            value = np.nan
            if 0 <= t - lag < len(X):
                v, b = X[t - lag, i], X[o, i]
                value = 100 * (v / b - 1) if macro["pct"][i] else v - b
            out[f"macro_{name}_chg{lag}"] = np.full(n, value)
    return out


def macro_feature_names(macro):
    return [f"macro_{n}_chg{lag}" for n in macro["names"] for lag in MACRO_LAGS] if macro else []


def _rows(A, o, horizons, st, codes, holidays, macro=None):
    n = A.shape[1]
    region = codes["region"].to_numpy()
    scale = np.where(np.isfinite(st["lv12"]) & (st["lv12"] > 0), st["lv12"],
                     np.where(np.isfinite(st["lvall"]) & (st["lvall"] > 0), st["lvall"], 1.0))
    blank = np.full(n, np.nan)
    cyc = st["cycle"]
    frames = []
    for h in horizons:
        t = o + h
        anchor = o - ((o - t) % 12)
        tm = _calendar_month(t)
        on_phase = np.where(cyc > 0, (t % np.maximum(cyc, 1)) == st["phase"], -1).astype(float)
        phase_level = np.where(cyc > 0, np.where(on_phase == 1, st["on"], st["off"]), np.nan)
        frame = {
            "h": h, "target_month": tm,
            "lv6": st["lv6"] / scale, "lv3": st["lv3"] / scale, "lv24": st["lv24"] / scale,
            "lvall": st["lvall"] / scale,
            "s1": A[anchor] / scale,
            "s2": (A[anchor - 12] if anchor >= 12 else blank) / scale,
            "s3": (A[anchor - 24] if anchor >= 24 else blank) / scale,
            "order_rate": st["order_rate"], "age": st["age"], "trailing_zeros": st["trailing_zeros"],
            "cycle": cyc, "on_phase": on_phase, "phase_level": phase_level / scale,
            "region_month_index": st["region_month_index"][region, tm],
            "log_scale": np.log1p(scale), "holiday_days": holidays[region, t],
            "scale": scale, "y": A[t] if t < len(A) else blank,
        }
        frame.update({c: codes[c].to_numpy() for c in CATEGORICAL})
        if macro:
            frame.update(_macro_features(macro, o, t, n))
        frame["origin"] = o
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True)


def fit_predict(A, horizon, codes, holidays, macro=None, threads=0, exclude=None):
    """A is the demand matrix up to the origin (rows = months). exclude (same shape) marks target
    cells not to learn from, such as one-off events. Returns P50/P10/P90 arrays of shape
    (horizon, n_series) and the number of training rows."""
    cut = len(A) - 1
    region_code = codes["region"].to_numpy()
    features = FEATURES + macro_feature_names(macro)
    train = []
    for o in range(max(MIN_HISTORY - 1, cut - LOOKBACK), cut, STEP):
        horizons = range(1, min(MAX_H, cut - o) + 1)
        rows = _rows(A, o, horizons, _origin_state(A, o, region_code), codes, holidays, macro)
        if exclude is not None:
            rows.loc[np.concatenate([exclude[o + h] for h in horizons]), "y"] = np.nan
        train.append(rows[rows.y.notna()])
    train = pd.concat(train, ignore_index=True)
    test = _rows(A, cut, range(1, horizon + 1), _origin_state(A, cut, region_code), codes, holidays, macro)
    weight = train.scale * 0.5 ** ((cut - train.origin) / HALFLIFE)
    data = lgb.Dataset(train[features], train.y / train.scale, weight=weight,
                       categorical_feature=CATEGORICAL, free_raw_data=False)
    objectives = [("p50", {"objective": "l1"})]
    objectives += [(f"p{round(q * 100)}", {"objective": "quantile", "alpha": q}) for q in QUANTILES]
    out = {}
    for name, objective in objectives:
        model = lgb.train({**PARAMS, **objective, "num_threads": threads}, data, num_boost_round=ROUNDS)
        out[name] = np.maximum(model.predict(test[features]) * test.scale.to_numpy(), 0).reshape(horizon, -1)
    if TWEEDIE_SHARE > 0:
        raw = lgb.Dataset(train[features], train.y, weight=0.5 ** ((cut - train.origin) / HALFLIFE),
                          categorical_feature=CATEGORICAL, free_raw_data=False)
        model = lgb.train({**PARAMS, "objective": "tweedie", "tweedie_variance_power": TWEEDIE_POWER,
                           "num_threads": threads}, raw, num_boost_round=ROUNDS)
        out["p50_l1"] = out["p50"]
        out["p50_tweedie"] = np.maximum(model.predict(test[features]), 0).reshape(horizon, -1)
        out["p50"] = (1 - TWEEDIE_SHARE) * out["p50_l1"] + TWEEDIE_SHARE * out["p50_tweedie"]
    return out, len(train)

"""Classical forecasts, matching demand_benchmark.py.

forecast() returns, for each method, an array of shape (horizon, n_series)
built only from training, the demand matrix up to and including the origin.
"""
import numpy as np
import pandas as pd

METHOD_KEYS = ("trailing12", "seasonal_naive", "seasonal_blend", "order_cycle")
INTERMITTENT_KEYS = ("croston", "sba", "tsb")


def column_means(values):
    counts = np.isfinite(values).sum(axis=0)
    return np.divide(np.nansum(values, axis=0), counts, out=np.full(values.shape[1], np.nan), where=counts > 0)


def recent_level(training, pairs, families):
    """Mean of the last 12 months; a series without them borrows its own history,
    then the family-region, family or overall level."""
    level = pd.Series(column_means(training[-12:]), index=pairs)
    family = pairs.get_level_values("sku").map(families)
    region = pairs.get_level_values("region")
    peers = level.groupby([family, region]).transform("mean")
    family_mean = level.groupby(family).transform("mean")
    history_mean = pd.Series(column_means(training), index=pairs)
    return level.fillna(history_mean).fillna(peers).fillna(family_mean).fillna(level.mean()).to_numpy()


def order_phases(training):
    """Detect every-2/3/6-month ordering in the last 24 months; return cycle, phase, on and off means."""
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


def intermittent(training, pairs, families, horizon, alpha=0.1, window=36):
    """Textbook intermittent-demand methods on the last 36 known months, as flat forecasts:
    Croston (smoothed order size / smoothed interval), SBA (Croston x (1 - alpha/2)) and TSB
    (smoothed order probability x smoothed order size). Series with no data borrow the
    recent level."""
    W = training[-window:]
    out = {k: np.full(W.shape[1], np.nan) for k in INTERMITTENT_KEYS}
    for j in range(W.shape[1]):
        x = W[:, j]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        nz = np.flatnonzero(x > 0)
        if len(nz) == 0:
            for k in out:
                out[k][j] = 0.0
            continue
        size, interval, last = x[nz[0]], nz[0] + 1.0, nz[0]
        for k in nz[1:]:
            size += alpha * (x[k] - size)
            interval += alpha * ((k - last) - interval)
            last = k
        out["croston"][j] = size / interval
        out["sba"][j] = (1 - alpha / 2) * size / interval
        prob, tsize = float(x[0] > 0), x[nz].mean()
        for v in x:
            prob += alpha * ((v > 0) - prob)
            if v > 0:
                tsize += alpha * (v - tsize)
        out["tsb"][j] = prob * tsize
    level = recent_level(training, pairs, families)
    return {k: np.repeat(np.where(np.isfinite(v), v, level)[None, :], horizon, 0) for k, v in out.items()}


def forecast(training, pairs, families, horizon):
    cut = len(training) - 1
    level = recent_level(training, pairs, families)
    cycle, phase, on, off = order_phases(training)
    out = {k: np.empty((horizon, training.shape[1])) for k in METHOD_KEYS}
    for i, h in enumerate(range(1, horizon + 1)):
        target = cut + h
        anchor = cut - ((cut - target) % 12)
        last_season = training[anchor]
        seasons = training[[a for a in (anchor, anchor - 12, anchor - 24) if a >= 0]]
        blend = (level + np.nansum(seasons, axis=0)) / (1 + np.isfinite(seasons).sum(axis=0))
        phase_level = np.where(target % np.maximum(cycle, 1) == phase, on, off)
        out["trailing12"][i] = level
        out["seasonal_naive"][i] = np.where(np.isfinite(last_season), last_season, level)
        out["seasonal_blend"][i] = blend
        out["order_cycle"][i] = np.where(cycle > 0, phase_level, blend)
    return out

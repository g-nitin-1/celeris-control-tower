"""Clean the macro indicators and screen which indicator leads each product family.

Family demand growth is year-over-year growth on series present in both months.
Indicators are year-over-year changes: points for PMI and capacity utilisation,
percent for the indices, and auto production growth as given (already a YoY rate).
For each family the strongest Spearman correlation over 8 indicators and leads of
1-6 months is picked on 2020-22 and then checked on Jan 2023-Oct 2026.
"""
from pathlib import Path

import pandas as pd

POINTS = {"ISM_Manufacturing_PMI", "Industrial_Util_Rate_Pct"}
AS_IS = {"Auto_Production_YoY_Pct"}
PERIODS = {"2020_22": ("2020-01", "2022-12"), "2023_26": ("2023-01", "2026-10")}
LEADS = range(1, 7)


def clean_macro(data_dir):
    """Return the cleaned monthly indicators (PeriodIndex) and a list of fixes."""
    raw = pd.read_csv(Path(data_dir) / "macro_indicators.csv")
    cols = [c for c in raw.columns if c not in ("Date", "Year", "Month")]
    fixes = [{"month": d, "indicator": "all", "fix": "month appears twice; kept the later row, "
              "which lies between its neighbours"} for d in raw.Date[raw.Date.duplicated()].unique()]
    m = raw.drop_duplicates("Date", keep="last").set_index("Date")[cols].astype(float)
    low = m.ISM_Manufacturing_PMI < 10
    for d in m.index[low]:
        fixes.append({"month": d, "indicator": "ISM_Manufacturing_PMI",
                      "fix": f"{m.at[d, 'ISM_Manufacturing_PMI']} -> {10 * m.at[d, 'ISM_Manufacturing_PMI']:.1f} (decimal shift)"})
    m.loc[low, "ISM_Manufacturing_PMI"] *= 10
    frac = m.index.str.startswith("2019") & (m.Auto_Production_YoY_Pct.abs() < 1)
    if frac.any():
        fixes.append({"month": "2019", "indicator": "Auto_Production_YoY_Pct",
                      "fix": f"{int(frac.sum())} months recorded as fractions; multiplied by 100"})
    m.loc[frac, "Auto_Production_YoY_Pct"] *= 100
    for c in cols:
        for d in m.index[m[c].isna()]:
            fixes.append({"month": d, "indicator": c, "fix": "missing; linear interpolation"})
    m = m.interpolate(limit_direction="both")
    m.index = pd.PeriodIndex(m.index, freq="M")
    return m, fixes


def yoy_changes(macro):
    out = pd.DataFrame(index=macro.index)
    for c in macro:
        if c in AS_IS:
            out[c] = macro[c]
        elif c in POINTS:
            out[c] = macro[c] - macro[c].shift(12)
        else:
            out[c] = 100 * (macro[c] / macro[c].shift(12) - 1)
    return out


def family_growth(panel):
    d = panel[["month", "sku", "region", "family", "demand"]].dropna()
    prev = d.assign(month=d.month + 12).rename(columns={"demand": "prev"})
    j = d.merge(prev[["month", "sku", "region", "prev"]], on=["month", "sku", "region"])
    g = j.groupby(["family", "month"])[["demand", "prev"]].sum()
    return (100 * (g.demand / g.prev - 1)).unstack("family")


def lead_lag(panel, macro):
    growth = family_growth(panel)
    x = yoy_changes(macro)
    rows = []
    for fam in growth.columns:
        for c in x.columns:
            for lead in LEADS:
                lagged = x[c].shift(lead).reindex(growth.index)
                rec = {"family": fam, "indicator": c, "lead_months": lead}
                for name, (a, b) in PERIODS.items():
                    sel = (growth.index >= pd.Period(a, "M")) & (growth.index <= pd.Period(b, "M"))
                    pair = pd.DataFrame({"y": growth[fam][sel], "x": lagged[sel]}).dropna()
                    rec[f"n_{name}"] = len(pair)
                    rec[f"rho_{name}"] = round(pair.y.corr(pair.x, method="spearman"), 3)
                rows.append(rec)
    return pd.DataFrame(rows)


def best_leads(grid):
    rows = []
    for fam, sub in grid.groupby("family"):
        pick = sub.loc[sub.rho_2020_22.abs().idxmax()]
        later = sub.loc[sub.rho_2023_26.abs().idxmax()]
        rows.append({"family": fam, "indicator": pick.indicator, "lead_months": int(pick.lead_months),
                     "rho_2020_22": pick.rho_2020_22, "rho_2023_26": pick.rho_2023_26,
                     "best_2023_26": f"{later.indicator}, lead {int(later.lead_months)}, rho {later.rho_2023_26:+.2f}"})
    return pd.DataFrame(rows)

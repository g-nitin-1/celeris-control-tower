"""Shared data loading, filters and chart styling for the Celeris dashboard.

Every number comes from the pipeline outputs in outputs/ (python3 run_pipeline.py); nothing is
typed in by hand. Colours follow the validated reference palette: three categorical slots
(blue, orange, aqua) in fixed order, one-hue bars for magnitude, blue/red around a gray midpoint
for signed values, and status colours only with an icon and a label.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PIPE = OUT / "pipeline"
FORECAST_START = "2026-11"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

PALETTE = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "axis": "#c3c2b7", "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "deemph": "#c3c2b7",
              "neg": "#2a78d6", "pos": "#e34948", "mid": "#f0efec"},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "axis": "#383835", "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70", "deemph": "#52514e",
             "neg": "#3987e5", "pos": "#e66767", "mid": "#383835"},
}
STATUS = {"critical": ("#d03b3b", "⛔"), "serious": ("#ec835a", "▲"), "warning": ("#fab219", "●"), "good": ("#0ca30c", "✓")}
FILTERS = {"family": "Product family", "sku": "SKU", "region": "Region", "channel": "Sales channel", "customer": "Customer"}


# ---------------------------------------------------------------- theme and chart styling
def mode():
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def colors():
    return PALETTE[mode()]


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def style(fig, height=320, legend=True, ytitle=None, xtitle=None, hover="x unified"):
    c = colors()
    fig.update_layout(
        height=height, paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        font=dict(family=FONT, color=c["ink2"], size=13), margin=dict(l=8, r=16, t=40 if legend else 12, b=8),
        hovermode=hover, showlegend=legend,
        hoverlabel=dict(bgcolor=c["surface"], font=dict(color=c["ink"], family=FONT), bordercolor=c["axis"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)", font=dict(color=c["ink2"]),
                    traceorder="normal"),
        bargap=0.35, bargroupgap=0.08)
    fig.update_xaxes(showgrid=False, linecolor=c["axis"], linewidth=1, tickfont=dict(color=c["muted"]), automargin=True,
                     title=xtitle, zeroline=False, showspikes=hover == "x unified", spikecolor=c["axis"], spikethickness=1,
                     spikedash="solid", spikemode="across")
    fig.update_yaxes(gridcolor=c["grid"], gridwidth=1, linecolor=c["axis"], tickfont=dict(color=c["muted"]), automargin=True,
                     title=dict(text=ytitle, font=dict(color=c["muted"], size=12)) if ytitle else None, zeroline=False,
                     separatethousands=True)
    return fig


def compact_ticks(fig, vmax, axis="y", money=False, n=5):
    """Clean round ticks, compact on axes that reach 10,000 (0 / 50K / 100K), in full below."""
    if not vmax or not np.isfinite(vmax) or vmax <= 0:
        return fig
    raw = vmax / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    vals = list(np.arange(0, vmax * 1.08 + step, step))
    pre = "$" if money else ""

    def lab(v):
        if vmax < 10000:
            return f"{pre}{v:,.0f}"
        for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if vmax >= div:
                s = f"{v / div:,.1f}".rstrip("0").rstrip(".")
                return f"{pre}{s}{suf}" if v else "0"
        return f"{pre}{v:,.0f}"
    upd = dict(tickvals=vals, ticktext=[lab(v) for v in vals])
    (fig.update_yaxes if axis == "y" else fig.update_xaxes)(**upd)
    return fig


def show(fig, table=None, key=None, caption=None):
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})
    if caption:
        st.caption(caption)
    if table is not None:
        with st.expander("Table view"):
            st.dataframe(table, width="stretch", hide_index=True)


def hbars(df, label, value, title=None, color=None, fmt=",.0f", height=None, hover_extra=None, ordered=False):
    """Ranked horizontal bars, one hue, value at the tip (bars capped near 24px). ordered=True keeps
    the rows' own order (for categories with a natural order, first row at the top)."""
    c = colors()
    df = df.iloc[::-1] if ordered else df.sort_values(value)
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h", marker=dict(color=color or c["s1"], cornerradius=4),
        width=min(0.65, 24 / 34),
        text=[format(v, fmt) for v in df[value]], textposition="outside", textfont=dict(color=c["ink2"]),
        cliponaxis=False, hovertemplate="%{y}: <b>%{x:" + fmt + "}</b>" + (hover_extra or "") + "<extra></extra>"))
    style(fig, height=height or max(140, 34 * len(df) + 40), legend=False, hover="closest")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]))
    fig.update_xaxes(showgrid=True, gridcolor=c["grid"], showticklabels=False)
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=14, color=c["ink"]), x=0, y=0.98))
    return fig


def month_dt(s):
    return pd.to_datetime(pd.Series(s).astype(str) + "-01")


def timeline(hist, fc, value="units", shipments=False, height=360):
    """History and forecast on one continuous timeline, forecast start marked."""
    c = colors()
    fig = go.Figure()
    hx, fx = month_dt(hist.month), month_dt(fc.month)
    unit = "$" if value == "revenue" else ""
    num = ",.0f"
    counted = "known" in hist and "series" in hist
    fig.add_trace(go.Scatter(x=hx, y=hist.demand, mode="lines", name="History: estimated demand",
                             line=dict(color=c["s1"], width=2, shape="linear"),
                             customdata=np.c_[hist.known, hist.series] if counted else None,
                             hovertemplate=f"<b>{unit}%{{y:{num}}}</b> demand"
                                           + (" · known for %{customdata[0]} of %{customdata[1]} series" if counted else "")
                                           + "<extra></extra>"))
    fig.add_trace(go.Scatter(x=fx, y=fc.p90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fx, y=fc.p10, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=rgba(c["s2"], 0.14), name="Forecast: sum of item-level P10–P90",
                             customdata=np.c_[fc.p10, fc.p90],
                             hovertemplate=f"Sum of item P10–P90 <b>{unit}%{{customdata[0]:{num}}} – {unit}%{{customdata[1]:{num}}}</b><extra></extra>"))
    if shipments and "shipped" in hist:
        fig.add_trace(go.Scatter(x=hx, y=hist.shipped, mode="lines", name="History: shipped",
                                 line=dict(color=c["s3"], width=2), hovertemplate=f"<b>{unit}%{{y:{num}}}</b> shipped<extra></extra>"))
    fig.add_trace(go.Scatter(x=fx, y=fc.p50, mode="lines", name="Forecast (P50)", line=dict(color=c["s2"], width=2),
                             hovertemplate=f"<b>{unit}%{{y:{num}}}</b> forecast<extra></extra>"))
    start = pd.Timestamp(FORECAST_START + "-01")
    fig.add_vline(x=start, line_width=1, line_color=c["muted"])
    fig.add_annotation(x=start, y=1.0, yref="paper", text="Forecast →", showarrow=False, xanchor="left", yanchor="top",
                       xshift=6, font=dict(color=c["ink2"], size=12))
    if len(fc):
        last = fc.iloc[-1]
        fig.add_annotation(x=fx.iloc[-1], y=last.p50, text=fmt_compact(last.p50, money=value == "revenue"),
                           showarrow=False, xanchor="left", xshift=6, font=dict(color=c["ink2"], size=12))
    fig.update_xaxes(range=[pd.Timestamp("2018-12-15"), pd.Timestamp("2028-11-15")])
    style(fig, height=height, ytitle=None if value == "revenue" else "units")
    fig.update_yaxes(rangemode="tozero")
    top = np.nanmax([hist.demand.max() if len(hist) else 0, fc.p90.max() if len(fc) else 0])
    compact_ticks(fig, top, money=value == "revenue")
    return fig


def fmt_compact(v, money=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    sign = "-" if v < 0 else ""
    v = abs(v)
    pre = "$" if money else ""
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"{sign}{pre}{v / div:.1f}{suf}"
    return f"{sign}{pre}{v:,.0f}"


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading pipeline outputs…")
def load():
    """Loaded once per server and shared by every session (views never modify these tables)."""
    need = [PIPE / "history_clean.csv.gz", PIPE / "forecast_dashboard.csv", PIPE / "anomaly_register.csv",
            PIPE / "series_profile.csv", PIPE / "data_quality_issues.csv", OUT / "backtest" / "predictions.csv.gz"]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        return {"missing": missing}
    d = {}
    d["history"] = pd.read_csv(PIPE / "history_clean.csv.gz", low_memory=False)
    d["forecast"] = pd.read_csv(PIPE / "forecast_dashboard.csv").rename(columns={
        "SKU_ID": "sku", "Region": "region", "Product_Family": "family", "Sales_Channel": "channel",
        "Customer_Name": "customer", "Date": "month", "Business_Unit": "business_unit"})
    d["anomalies"] = pd.read_csv(PIPE / "anomaly_register.csv", low_memory=False)
    d["profiles"] = pd.read_csv(PIPE / "series_profile.csv")
    d["dq_issues"] = pd.read_csv(PIPE / "data_quality_issues.csv")
    d["dq"] = json.loads((PIPE / "data_quality_report.json").read_text())
    d["stockouts"] = pd.read_csv(PIPE / "stockouts_clean.csv")
    d["master"] = pd.read_csv(PIPE / "sku_master_clean.csv", dtype=str, keep_default_na=False)
    d["backtest"] = pd.read_csv(OUT / "backtest" / "predictions.csv.gz", low_memory=False)
    d["protocol"] = json.loads((OUT / "backtest" / "protocol.json").read_text())
    d["macro_grid"] = pd.read_csv(OUT / "analysis" / "macro_lead_lag.csv")
    d["macro_best"] = pd.read_csv(OUT / "analysis" / "macro_best_leads.csv")
    d["macro"] = pd.read_csv(OUT / "analysis" / "macro_indicators_clean.csv")
    d["macro_fixes"] = pd.read_csv(OUT / "analysis" / "macro_fixes.csv")
    return d


def data():
    d = load()
    if "missing" in d:
        st.error("Pipeline outputs not found: " + ", ".join(d["missing"]) + '. Run "python3 run_pipeline.py" first.')
        st.stop()
    return d


# ---------------------------------------------------------------- filters (one set; Data health and Macro are global)
def sidebar_filters():
    d = data()
    prof = d["profiles"]
    st.sidebar.markdown("**Filters** · apply to every view except Data health and Macro lead/lag, which are global")
    f = {}
    f["family"] = st.sidebar.multiselect(FILTERS["family"], sorted(prof.family.dropna().unique()), key="f_family")
    opts = prof[prof.family.isin(f["family"])] if f["family"] else prof
    f["sku"] = st.sidebar.multiselect(FILTERS["sku"], sorted(opts.sku.unique()), key="f_sku")
    f["region"] = st.sidebar.multiselect(FILTERS["region"], sorted(prof.region.dropna().unique()), key="f_region")
    f["channel"] = st.sidebar.multiselect(FILTERS["channel"], sorted(prof.channel.dropna().unique()), key="f_channel")
    f["customer"] = st.sidebar.multiselect(FILTERS["customer"], sorted(prof.customer.dropna().unique()), key="f_customer")
    st.session_state["filters"] = f
    active = [f"{FILTERS[k]}: {', '.join(v[:3])}{'…' if len(v) > 3 else ''}" for k, v in f.items() if v]
    st.sidebar.caption("Showing: " + ("; ".join(active) if active else "everything"))
    return f


def filtered(df, cols=None):
    f = st.session_state.get("filters", {})
    cols = cols or {k: k for k in FILTERS}
    mask = pd.Series(True, index=df.index)
    for k, col in cols.items():
        if f.get(k) and col in df:
            mask &= df[col].isin(f[k])
    return df[mask]


def scope_note():
    f = st.session_state.get("filters", {})
    active = [FILTERS[k].lower() for k, v in f.items() if v]
    return "Filtered by " + ", ".join(active) + "." if active else "All products, regions, channels and customers."


# ---------------------------------------------------------------- shared aggregations
def monthly_history(h, value="units"):
    col = {"units": "demand", "revenue": "demand_value_usd"}[value]
    ship = "units_shipped" if value == "units" else "revenue_usd"
    g = h.groupby("month")
    # min_count=1: a month whose values are all unknown stays unknown (a gap in the chart), not zero.
    # known / series: how many series in scope have a known value that month, so a partial total shows.
    return pd.DataFrame({"demand": g[col].sum(min_count=1), "shipped": g[ship].sum(min_count=1),
                         "known": g[col].count(), "series": g.size()}).reset_index()


def monthly_forecast(fc, value="units"):
    cols = ["revenue_p10_usd", "revenue_p50_usd", "revenue_p90_usd"] if value == "revenue" else ["P10", "P50", "P90"]
    g = fc.groupby("month")[cols].sum().reset_index()
    g.columns = ["month", "p10", "p50", "p90"]
    return g


def wape_bias(df, col):
    a = df.actual.sum()
    e = df[col] - df.actual
    return (100 * e.abs().sum() / a, 100 * e.sum() / a) if a > 0 else (np.nan, np.nan)

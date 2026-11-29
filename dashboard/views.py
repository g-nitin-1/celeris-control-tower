"""The dashboard's views. Required: Executive overview, Data health, Demand explorer,
Anomaly monitor, Forecast & accuracy. Optional: Stockouts & lost sales, Lifecycle, Procurement
plan (P90), Exceptions, Macro lead/lag, Data download."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (STATUS, colors, compact_ticks, data, filtered, fmt_compact, hbars, month_dt, monthly_forecast,
                    monthly_history, rgba, scope_note, show, style, timeline, wape_bias)

LAST12 = ("2025-11", "2026-10")
NEXT12 = ("2026-11", "2027-10")
KIND_SLOT = {"data error": "s1", "real event": "s2", "outlier": "s3", "real event (forecast)": "s2"}
KIND_SYMBOL = {"data error": "circle", "real event": "diamond", "outlier": "triangle-up", "real event (forecast)": "diamond-open"}


def hero(value, label, sub=None):
    c = colors()
    st.markdown(
        f"<div style='font-family:system-ui,-apple-system,\"Segoe UI\",sans-serif'>"
        f"<div style='font-size:14px;color:{c['ink2']}'>{label}</div>"
        f"<div style='font-size:52px;font-weight:600;line-height:1.1;color:{c['ink']}'>{value}</div>"
        + (f"<div style='font-size:14px;color:{c['ink2']}'>{sub}</div>" if sub else "") + "</div>",
        unsafe_allow_html=True)


def grouped_hbars(df, label, a, b, a_name, b_name, height=None):
    c = colors()
    df = df.sort_values(b)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=df[label], x=df[a], name=a_name, orientation="h", marker=dict(color=c["s1"], cornerradius=4),
                         hovertemplate="%{y}: <b>%{x:,.0f}</b> " + a_name.lower() + "<extra></extra>"))
    fig.add_trace(go.Bar(y=df[label], x=df[b], name=b_name, orientation="h", marker=dict(color=c["s2"], cornerradius=4),
                         hovertemplate="%{y}: <b>%{x:,.0f}</b> " + b_name.lower() + "<extra></extra>"))
    style(fig, height=height or max(180, 52 * len(df) + 60), hover="closest")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.1)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]))
    fig.update_xaxes(showgrid=True, gridcolor=c["grid"])
    compact_ticks(fig, float(df[[a, b]].max().max()), axis="x", n=4)
    return fig


def diverging_hbars(df, label, value, fmt="+.1f", suffix="%", ordered=False):
    c = colors()
    df = df.iloc[::-1] if ordered else df.sort_values(value)
    fig = go.Figure(go.Bar(
        x=df[value], y=df[label], orientation="h",
        marker=dict(color=[c["neg"] if v < 0 else c["pos"] for v in df[value]], cornerradius=4),
        text=[format(v, fmt) + suffix for v in df[value]], textposition="outside", cliponaxis=False,
        textfont=dict(color=c["ink2"]), hovertemplate="%{y}: <b>%{x:" + fmt + "}" + suffix + "</b><extra></extra>"))
    style(fig, height=max(150, 34 * len(df) + 40), legend=False, hover="closest")
    fig.add_vline(x=0, line_width=1, line_color=c["axis"])
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]))
    lo, hi = min(0.0, float(df[value].min())), max(0.0, float(df[value].max()))
    pad = 0.4 * max(hi - lo, 1.0)
    fig.update_xaxes(showgrid=True, gridcolor=c["grid"], ticksuffix=suffix, range=[lo - pad, hi + pad])
    return fig


# ======================================================================= 1. Executive overview
def executive():
    d = data()
    st.title("Executive overview")
    st.caption(scope_note() + " History is estimated unconstrained demand (stockouts corrected); the forecast is "
               "November 2026 – May 2028.")
    h, fc = filtered(d["history"]), filtered(d["forecast"])
    bt = filtered(d["backtest"])
    total, p10, p90 = fc.P50.sum(), fc.P10.sum(), fc.P90.sum()
    nxt = fc[fc.month.between(*NEXT12)].P50.sum()
    last = h[h.month.between(*LAST12)].demand.sum()
    w, b = wape_bias(bt, "blend_rules") if len(bt) else (np.nan, np.nan)
    col1, col2 = st.columns([1.3, 2])
    with col1:
        hero(f"{total:,.0f}", "Forecast demand, Nov 2026 – May 2028 (units)",
             f"Sum of item-level P10 – P90: {fmt_compact(p10)} – {fmt_compact(p90)} units")
    with col2:
        k = st.columns(3)
        k[0].metric("Next 12 months vs last 12", fmt_compact(nxt),
                    f"{100 * (nxt / last - 1):+.1f}%" if last else None, delta_color="off")
        k[1].metric("Forecast revenue, 19 months", fmt_compact(fc.revenue_p50_usd.sum(), money=True),
                    help="List prices with the announced rises: +4.5% Jan 2027, +4.0% Jan 2028")
        k[2].metric(f"Backtest WAPE (bias {b:+.1f}%)" if not np.isnan(b) else "Backtest WAPE",
                    f"{w:.1f}%" if not np.isnan(w) else "–",
                    help="Submitted model on the three official 19-month windows, for the current filters. "
                         "Negative bias means under-forecasting.")
    ship = st.toggle("Also show shipped units (before stockout correction)", value=False)
    hm, fm = monthly_history(h, "units"), monthly_forecast(fc, "units")
    show(timeline(hm, fm, "units", shipments=ship), table=pd.concat([hm.assign(kind="history"), fm.assign(kind="forecast")]),
         key="exec_units")
    st.markdown("**Revenue at list price**")
    hr, fr = monthly_history(h, "revenue"), monthly_forecast(fc, "revenue")
    show(timeline(hr, fr, "revenue", height=300), table=pd.concat([hr.assign(kind="history"), fr.assign(kind="forecast")]),
         key="exec_rev", caption="History: estimated demand × list price. Forecast: P50 units × list price with announced rises.")
    st.markdown("**Mix: last 12 months against the next 12** (units)")
    cols = st.columns(3)
    for col, (dim, name) in zip(cols, (("family", "Product family"), ("region", "Region"), ("channel", "Sales channel"))):
        a = h[h.month.between(*LAST12)].groupby(dim).demand.sum().rename("last 12 months")
        n = fc[fc.month.between(*NEXT12)].groupby(dim).P50.sum().rename("next 12 months")
        t = pd.concat([a, n], axis=1).fillna(0).reset_index().rename(columns={dim: name})
        t["change %"] = (100 * (t["next 12 months"] / t["last 12 months"].replace(0, np.nan) - 1)).round(1)
        with col:
            st.caption(name)
            show(grouped_hbars(t, name, "last 12 months", "next 12 months", "Last 12 months", "Next 12 months",
                               height=max(220, 48 * len(t) + 70)), table=t, key=f"mix_{dim}")


# ======================================================================= 2. Data health
def data_health():
    d = data()
    rep, issues = d["dq"], d["dq_issues"]
    st.title("Data health")
    st.caption("Every check on every source file, the rows it affected and what the pipeline did. "
               "Counts are for the raw files; filters do not apply here.")
    ba = rep["before_after"]
    k = st.columns(4)
    k[0].metric("Raw sales rows", f"{ba['rows']['raw']:,}")
    k[1].metric("After removing repeated loads", f"{ba['rows']['after removing repeated loads']:,}")
    k[2].metric("Clean month-SKU-region rows", f"{ba['rows']['clean month-SKU-region rows']:,}")
    k[3].metric("Checks that found issues", f"{(issues.rows_affected > 0).sum()} of {len(issues)}")
    st.markdown("**Before and after cleaning**")
    fmt = lambda v: "" if v == "" else (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}")
    rows = [{"measure": m, "before": fmt(v.get("before", "")), "after": fmt(v.get("after", ""))} for m, v in ba.items() if m != "rows"]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.markdown("**Issues by type and source file** (rows affected)")
    files = ["All files"] + sorted(issues.file.unique())
    pick = st.radio("Source file", files, horizontal=True, label_visibility="collapsed")
    t = issues if pick == "All files" else issues[issues.file == pick]
    t = t[t.rows_affected > 0].assign(issue=lambda x: x.check + "  ·  " + x.file)
    top = t.nlargest(15, "rows_affected")
    show(hbars(top, "issue", "rows_affected"), table=t[["file", "check", "rows_affected", "action", "example"]], key="dq_bars",
         caption=f"The 15 largest of {len(t)} issues; the table lists every check and the action taken.")
    st.markdown("**Clean history: what each month-SKU-region row holds**")
    h = d["history"]
    rs = h.record_status.value_counts().rename_axis("status").reset_index(name="rows")
    labels = {"order": "order", "zero order": "zero order (recorded)", "no record": "no record (not a zero)",
              "quantity unknown": "quantity unknown"}
    rs["status"] = rs.status.map(labels)
    show(hbars(rs, "status", "rows"), table=rs, key="dq_status",
         caption="A missing row is not a zero (rule 3): months with no record stay unknown.")


# ======================================================================= 3. Demand explorer
def demand_explorer():
    d = data()
    c = colors()
    st.title("Demand explorer")
    st.caption(scope_note() + " Drill down family → SKU → region → customer.")
    h = filtered(d["history"])
    cols = st.columns(4)
    fam = cols[0].selectbox("Family", ["All"] + sorted(h.family.dropna().unique()))
    h1 = h if fam == "All" else h[h.family == fam]
    sku = cols[1].selectbox("SKU", ["All"] + sorted(h1.sku.unique()))
    h2 = h1 if sku == "All" else h1[h1.sku == sku]
    reg = cols[2].selectbox("Region", ["All"] + sorted(h2.region.unique()))
    h3 = h2 if reg == "All" else h2[h2.region == reg]
    cus = cols[3].selectbox("Customer", ["All"] + sorted(h3.customer.dropna().unique()))
    sel = h3 if cus == "All" else h3[h3.customer == cus]
    level = next((lv for lv, v in (("family", fam), ("sku", sku), ("region", reg), ("customer", cus)) if v == "All"), None)
    if level:
        nxt = sel[sel.month.between(*LAST12)].groupby(level).demand.sum().reset_index().rename(columns={"demand": "units, last 12 months"})
        nxt = nxt.sort_values("units, last 12 months", ascending=False).head(15)
        st.markdown(f"**Next level down: {level}** (top 15 by demand, last 12 months)")
        show(hbars(nxt, level, "units, last 12 months"), table=nxt, key="de_next")
    m = sel.groupby("month").agg(demand=("demand", lambda s: s.sum(min_count=1)), known=("demand", "count"),
                                 series=("demand", "size"), zero=("record_status", lambda s: (s == "zero order").sum()),
                                 norec=("record_status", lambda s: (s == "no record").sum())).reset_index()
    single = sel[["sku", "region"]].drop_duplicates().shape[0] == 1
    fig = go.Figure()
    x = month_dt(m.month)
    fig.add_trace(go.Scatter(x=x, y=m.demand, mode="lines", name="Estimated demand", line=dict(color=c["s1"], width=2),
                             customdata=np.c_[m.known, m.series],
                             hovertemplate="<b>%{y:,.0f}</b> units · known for %{customdata[0]} of %{customdata[1]} series"
                                           "<extra></extra>"))
    if single:
        z = m[m.zero > 0]
        fig.add_trace(go.Scatter(x=month_dt(z.month), y=[0] * len(z), mode="markers", name="Zero-order month",
                                 marker=dict(color=c["s2"], size=9, symbol="diamond", line=dict(color=c["surface"], width=2)),
                                 hovertemplate="zero order<extra></extra>"))
        n = m[m.norec > 0]
        fig.add_trace(go.Scatter(x=month_dt(n.month), y=[0] * len(n), mode="markers", name="No record (not a zero)",
                                 marker=dict(color=c["s3"], size=9, symbol="triangle-up", line=dict(color=c["surface"], width=2)),
                                 hovertemplate="no record<extra></extra>"))
        s = sel.sku.iloc[0]
        mrow = d["master"].set_index("SKU_ID").loc[s] if s in set(d["master"].SKU_ID) else None
        if mrow is not None:
            for when, name in ((mrow.Launch_Date, "launch"), (mrow.EOL_Date, "end of life")):
                if when and "2019-01" <= when <= "2028-05":
                    fig.add_vline(x=pd.Timestamp(when + "-01"), line_width=1, line_color=c["muted"])
                    fig.add_annotation(x=pd.Timestamp(when + "-01"), y=1, yref="paper", text=name, showarrow=False,
                                       xanchor="left", yanchor="top", xshift=4, font=dict(color=c["ink2"], size=12))
    style(fig, height=340, legend=single, ytitle="units")
    compact_ticks(fig, float(m.demand.max()) if len(m) else 0)
    st.markdown("**Demand over time** (a month's total covers the series whose demand is known; the tooltip and "
                "table give the count)")
    show(fig, table=m.rename(columns={"known": "series with known demand", "series": "series in scope",
                                      "zero": "zero-order series", "norec": "no-record series"}), key="de_ts")
    left, right = st.columns(2)
    with left:
        s = sel[sel.month.between("2023-01", "2025-12")].copy()
        s["year"] = s.month.str[:4]
        s["norm"] = s.demand / s.groupby(["sku", "region", "year"]).demand.transform("mean")
        idx = s.assign(mo=s.month.str[5:7].astype(int)).groupby("mo").norm.mean().reindex(range(1, 13))
        t = pd.DataFrame({"month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                          "index": idx.round(2).to_numpy()})
        fig = go.Figure(go.Bar(x=t.month, y=t["index"], marker=dict(color=c["s1"], cornerradius=4),
                               hovertemplate="%{x}: <b>%{y:.2f}</b> × the series' yearly mean<extra></extra>"))
        style(fig, height=280, legend=False, hover="closest")
        fig.add_hline(y=1, line_width=1, line_color=c["axis"])
        st.markdown("**Seasonality** (2023–2025, demand ÷ the series' yearly mean)")
        show(fig, table=t, key="de_season")
    # The series in this selection, matched as SKU-region pairs (not every SKU in every region).
    # Every series with history in the selection, even one that has since switched customer.
    pairs = set(zip(sel.sku, sel.region))
    allp = d["profiles"]
    in_sel = allp[[k in pairs for k in zip(allp.sku, allp.region)]]
    with right:
        pr = in_sel
        ic = pr.intermittency_class.value_counts().rename_axis("class").reset_index(name="series")
        st.markdown("**Intermittency class** (Syntetos–Boylan, last 24 months)")
        show(hbars(ic, "class", "series", height=max(200, 34 * len(ic) + 40)), table=ic, key="de_ic")
    st.markdown("**Series in this selection**")
    pr = in_sel
    st.dataframe(pr[["sku", "region", "customer", "channel", "lifecycle_status", "launch", "end_of_life", "cadence",
                     "intermittency_class", "zero_share_pct", "mean_last12", "account_switch_month", "lost_account",
                     "forecast_p50_19m"]].rename(columns={"customer": "current customer", "channel": "current channel",
                                                         "forecast_p50_19m": "series forecast, 19 months (P50)"}),
                 width="stretch", hide_index=True)


# ======================================================================= 4. Anomaly monitor
def anomaly_monitor():
    d = data()
    c = colors()
    st.title("Anomaly monitor")
    st.caption(scope_note() + " Data errors were corrected; real events were kept and modelled or left out of "
               "training; outliers were kept and flagged.")
    a = filtered(d["anomalies"]).replace({"kind": {"real event (forecast)": "real event"}})
    cnt = a.groupby(["kind", "type"]).size().reset_index(name="entries").sort_values("entries")
    fig = go.Figure()
    for kind in ("data error", "real event", "outlier"):
        t = cnt[cnt.kind == kind]
        if len(t):
            fig.add_trace(go.Bar(y=t.type, x=t.entries, orientation="h", name=kind,
                                 marker=dict(color=c[KIND_SLOT[kind]], cornerradius=4),
                                 text=[f"{v:,}" for v in t.entries], textposition="outside", cliponaxis=False,
                                 textfont=dict(color=c["ink2"]),
                                 hovertemplate="%{y}: <b>%{x:,}</b><extra>" + kind + "</extra>"))
    style(fig, height=max(260, 26 * len(cnt) + 80), hover="closest")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]), categoryorder="total ascending")
    fig.update_xaxes(showgrid=True, gridcolor=c["grid"])
    compact_ticks(fig, float(cnt.entries.max()) if len(cnt) else 0, axis="x", n=4)
    st.markdown("**Register entries by type**")
    show(fig, table=cnt, key="an_counts")
    st.markdown("**Flagged points on one series**")
    per = a.groupby(["sku", "region"]).size().sort_values(ascending=False)
    if per.empty:
        st.info("No anomalies for this selection.")
        return
    options = [f"{s} · {r}" for s, r in per.index]
    pick = st.selectbox("Series (most entries first)", options)
    s, r = pick.split(" · ")
    h = d["history"]
    h = h[(h.sku == s) & (h.region == r)]
    pts = a[(a.sku == s) & (a.region == r)]
    fig = go.Figure(go.Scatter(x=month_dt(h.month), y=h.demand, mode="lines", name="Estimated demand",
                               line=dict(color=c["deemph"], width=2), hovertemplate="<b>%{y:,.0f}</b> units<extra></extra>"))
    yval = h.set_index("month").demand
    for kind in ("data error", "real event", "outlier"):
        t = pts[pts.kind == kind]
        if len(t):
            y = [yval.get(m, np.nan) for m in t.month]
            y = [v if pd.notna(v) else 0 for v in y]
            fig.add_trace(go.Scatter(
                x=month_dt(t.month), y=y, mode="markers", name=kind,
                marker=dict(color=c[KIND_SLOT[kind]], size=11, symbol=KIND_SYMBOL[kind], line=dict(color=c["surface"], width=2)),
                customdata=np.c_[t.type, t.reason.fillna(""), t.action.fillna(""), t.value_before.astype(str), t.value_after.astype(str)],
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[3]} → %{customdata[4]}<br>%{customdata[1]}<br>"
                              "<i>%{customdata[2]}</i><extra>" + kind + "</extra>"))
    style(fig, height=360, ytitle="units", hover="closest")
    show(fig, table=pts[["month", "kind", "type", "value_before", "value_after", "measure", "reason", "action"]], key="an_series")


# ======================================================================= 5. Forecast & accuracy
def forecast_accuracy():
    d = data()
    c = colors()
    st.title("Forecast & accuracy")
    st.caption(scope_note() + " Accuracy comes from the three official 19-month backtest windows, each starting in "
               "November like the real forecast, recomputed for the current filters.")
    h, fc = filtered(d["history"]), filtered(d["forecast"])
    show(timeline(monthly_history(h), monthly_forecast(fc)), key="fa_tl",
         table=monthly_forecast(fc).rename(columns={"p10": "sum of item P10", "p50": "P50", "p90": "sum of item P90"}))
    bt = filtered(d["backtest"])
    if bt.empty:
        st.info("No backtest rows for this selection.")
        return
    windows = ["All windows (pooled)"] + sorted(bt.window.unique())
    win = st.radio("Backtest window", windows, horizontal=True)
    b = bt if win == windows[0] else bt[bt.window == win]
    w, bias = wape_bias(b, "blend_rules")
    inside = ((b.actual >= b.p10) & (b.actual <= b.p90)).mean() * 100
    classical_names = {"croston": "Croston", "sba": "SBA", "tsb": "TSB", "trailing12": "trailing 12 months",
                       "seasonal_naive": "seasonal naïve", "seasonal_blend": "seasonal blend", "order_cycle": "order cycle"}
    base = {name: v for m, name in classical_names.items() if m in b and np.isfinite(v := wape_bias(b, m)[0])}
    k = st.columns(4)
    k[0].metric("WAPE, submitted model", f"{w:.1f}%" if np.isfinite(w) else "–")
    k[1].metric("Bias", f"{bias:+.1f}%" if np.isfinite(bias) else "–", help="Negative = under-forecast")
    if base:
        best_name = min(base, key=base.get)
        k[2].metric(f"Best classical baseline ({best_name})", f"{base[best_name]:.1f}%",
                    help="Lowest WAPE of the seven classical methods for this selection")
    else:
        k[2].metric("Best classical baseline", "–", help="WAPE is undefined when actual demand is zero")
    k[3].metric("Actuals inside P10–P90", f"{inside:.1f}%",
                help="Share of SKU-region-months whose actual fell inside their own P10–P90 range; target about 80%")
    if not np.isfinite(w):
        st.info("WAPE and bias are undefined for this selection: its actual demand in the backtest windows is zero.")
        return
    methods = {"croston": "Croston", "sba": "SBA", "tsb": "TSB", "trailing12": "Trailing 12 months",
               "seasonal_naive": "Seasonal naïve", "seasonal_blend": "Seasonal blend", "order_cycle": "Seasonal blend + order cycle",
               "lgbm": "LightGBM (two-loss average)", "blend_unanchored": "Blend before level anchor",
               "blend": "Blend, level-anchored (before rules)", "blend_rules": "Submitted model"}
    t = pd.DataFrame([{"method": name, "WAPE %": wape_bias(b, m)[0], "bias %": wape_bias(b, m)[1]}
                      for m, name in methods.items() if m in b])
    labels = [f"{v:.1f}%" for v in t["WAPE %"]]  # from unrounded values, so labels match the reports
    t = t.assign(label=labels).round({"WAPE %": 2, "bias %": 2}).sort_values("WAPE %", ascending=False)
    fig = go.Figure(go.Bar(x=t["WAPE %"], y=t.method, orientation="h",
                           marker=dict(color=[c["s1"] if m == "Submitted model" else c["deemph"] for m in t.method], cornerradius=4),
                           text=t.label, textposition="outside", cliponaxis=False,
                           textfont=dict(color=c["ink2"]), hovertemplate="%{y}: <b>%{x:.2f}%</b><extra></extra>"))
    style(fig, height=34 * len(t) + 40, legend=False, hover="closest")
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]))
    fig.update_xaxes(showgrid=True, gridcolor=c["grid"], ticksuffix="%")
    st.markdown("**WAPE by method** (lower is better; the submitted model highlighted)")
    ruled = b[b["rule"].fillna("").astype(str) != ""] if "rule" in b else b.iloc[:0]
    if len(ruled):
        before, after = round(wape_bias(ruled, "blend")[0], 1), round(wape_bias(ruled, "blend_rules")[0], 1)
        change = (f"falls from {before:.1f}% to {after:.1f}%" if after < before else
                  f"rises from {before:.1f}% to {after:.1f}%" if after > before else f"stays at {after:.1f}%")
        rule_note = (f" In this selection the rules changed {len(ruled):,} scored rows ({' and '.join(sorted(ruled['rule'].unique()))}); "
                     f"on those rows WAPE {change}.")
    else:
        rule_note = " No scored row in this selection was changed by a rule."
    show(fig, table=t.drop(columns="label"), key="fa_methods",
         caption="The submitted model is the level-anchored blend plus the business rules, applied at each backtest origin "
                 "with only the data known then." + rule_note + " The anchor trims the bias at no cost in row-level WAPE. Pooled over all "
                 "series, the anchored model is the most accurate method once forecasts are added up by region, by "
                 "family × region and in total; for family totals alone the order-cycle method is slightly better "
                 "(8.1% against 8.5%).")
    b = b.assign(horizon=pd.cut(b.h, [0, 3, 6, 12, 19], labels=["1–3 months", "4–6 months", "7–12 months", "13–19 months"]).astype(str))
    for dim, name in (("family", "Product family"), ("region", "Region"), ("horizon", "Months ahead")):
        g = pd.DataFrame([{name: k, "WAPE %": round(wape_bias(x, "blend_rules")[0], 1), "bias %": round(wape_bias(x, "blend_rules")[1], 1),
                           "rows": len(x)} for k, x in b.groupby(dim)])
        st.markdown(f"**By {name.lower()}**: WAPE and bias of the submitted model")
        l, r = st.columns(2)
        ordered = dim == "horizon"
        if ordered:
            g = g.set_index(name).reindex(["1–3 months", "4–6 months", "7–12 months", "13–19 months"]).dropna().reset_index()
        with l:
            show(hbars(g, name, "WAPE %", fmt=".1f", ordered=ordered), key=f"fa_w_{dim}")
        with r:
            show(diverging_hbars(g, name, "bias %", ordered=ordered), table=g, key=f"fa_b_{dim}")
    with st.expander("How the backtest works"):
        p = d["protocol"]
        st.markdown("\n".join(f"- **{k.replace('_', ' ')}**: {v}" for k, v in p.items() if isinstance(v, str)))
        ov = p.get("selection_overlap", {})
        if ov:
            st.markdown("- **target months shared with model selection**: " + "; ".join(f"{k}: {v}" for k, v in ov.items()))


# ======================================================================= 6. Stockouts & lost sales
def stockouts():
    d = data()
    c = colors()
    st.title("Stockouts & lost sales")
    st.caption(scope_note() + " From the stockout ledger (partial coverage) and the unreported shortage months found "
               "in the analysis.")
    s = filtered(d["stockouts"], {"family": "family", "sku": "SKU_ID", "region": "Region", "channel": "channel", "customer": "customer"})
    k = st.columns(4)
    due = s.Requested_Units.sum() + s.Carried_In_Units.sum()
    k[0].metric("Units requested", fmt_compact(s.Requested_Units.sum()))
    k[1].metric("Units shipped", fmt_compact(s.Shipped_Units.sum()))
    k[2].metric("Units lost for good", fmt_compact(s.Lost_Units.sum()))
    k[3].metric("Fill rate", f"{100 * s.Shipped_Units.sum() / due:.1f}%" if due else "–")
    m = s.groupby("Date")[["Shipped_Units", "Backordered_Units", "Lost_Units"]].sum().reset_index()
    fig = go.Figure()
    for col, name, slot in (("Shipped_Units", "Shipped", "s1"), ("Backordered_Units", "Backordered to next month", "s2"),
                            ("Lost_Units", "Lost", "s3")):
        fig.add_trace(go.Bar(x=month_dt(m.Date), y=m[col], name=name, marker=dict(color=c[slot], line=dict(color=c["surface"], width=1.5)),
                             hovertemplate="<b>%{y:,.0f}</b> " + name.lower() + "<extra></extra>"))
    style(fig, height=340, ytitle="units")
    fig.update_layout(barmode="stack", bargap=0.15)
    compact_ticks(fig, float(m[["Shipped_Units", "Backordered_Units", "Lost_Units"]].sum(axis=1).max()) if len(m) else 0)
    st.markdown("**What happened to the units due each month**")
    show(fig, table=m, key="so_stack")
    r = s.groupby("Reason").Lost_Units.sum().reset_index()
    st.markdown("**Lost units by cause**")
    show(hbars(r, "Reason", "Lost_Units"), table=r, key="so_reason")
    h = filtered(d["history"])
    u = h[h.shortage_unreported].groupby("month").size().reset_index(name="series-months")
    if len(u):
        st.markdown("**Unreported stockouts** (Electrical Assemblies in the chip shortage with no ledger row)")
        fig = go.Figure(go.Bar(x=month_dt(u.month), y=u["series-months"], marker=dict(color=c["s1"], cornerradius=4),
                               hovertemplate="<b>%{y}</b> series-months<extra></extra>"))
        style(fig, height=260, legend=False)
        show(fig, table=u, key="so_unrep", caption="Shipments here run at 0.73× normal; the model leaves these months out of training.")


# ======================================================================= 7. Lifecycle
def lifecycle():
    d = data()
    c = colors()
    st.title("Lifecycle: launches and end of life")
    st.caption(scope_note())
    m = d["master"]
    ev = m[(m.Lifecycle_Status != "Active") | (m.Replaces_SKU != "")]
    f = st.session_state.get("filters", {})
    if f.get("family"):
        ev = ev[ev.Product_Family.isin(f["family"])]
    if f.get("sku"):
        ev = ev[ev.SKU_ID.isin(f["sku"]) | ev.Replaces_SKU.isin(f["sku"])]
    st.dataframe(ev[["SKU_ID", "Product_Family", "Powertrain_Application", "Lifecycle_Status", "Launch_Date", "EOL_Date",
                     "Replaces_SKU", "Successor", "First_Sale", "Last_Sale"]], width="stretch", hide_index=True)
    # The SKU and family filters pick the hand-overs (above) but must not cut either side of one, so the
    # chart keeps both SKUs of each pair; region, channel and customer filters still apply.
    keep = {"region": "region", "channel": "channel", "customer": "customer"}
    fc, h = filtered(d["forecast"], keep), filtered(d["history"], keep)
    planned = ev[ev.Lifecycle_Status == "Planned Launch"]
    if planned.empty:
        return
    st.markdown("**Hand-over from the old SKU to its successor** (forecast, units per month, summed over regions)")
    cols = st.columns(len(planned))
    for col, row in zip(cols, planned.itertuples()):
        old, new = row.Replaces_SKU, row.SKU_ID
        a = pd.concat([h[h.sku == old].groupby("month").demand.sum(min_count=1), fc[fc.sku == old].groupby("month").P50.sum()])
        b = fc[fc.sku == new].groupby("month").P50.sum()
        a = a[a.index >= "2026-01"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=month_dt(a.index), y=a.values, name=f"{old} (ends {m.set_index('SKU_ID').EOL_Date.get(old, '')})",
                                 mode="lines", line=dict(color=c["s1"], width=2), hovertemplate="<b>%{y:,.0f}</b><extra>" + old + "</extra>"))
        fig.add_trace(go.Scatter(x=month_dt(b.index), y=b.values, name=f"{new} (launch {row.Launch_Date})", mode="lines",
                                 line=dict(color=c["s2"], width=2), hovertemplate="<b>%{y:,.0f}</b><extra>" + new + "</extra>"))
        fig.add_vline(x=pd.Timestamp("2026-11-01"), line_width=1, line_color=c["muted"])
        style(fig, height=300, ytitle="units")
        fig.update_layout(legend=dict(y=1.15))
        with col:
            show(fig, table=pd.DataFrame({f"{old} (predecessor)": a, f"{new} (successor)": b}).rename_axis("month").reset_index(),
                 key=f"lc_{new}")


# ======================================================================= 8. Procurement plan
def procurement():
    d = data()
    c = colors()
    st.title("Procurement plan from P90")
    st.caption(scope_note() + " Plan to each SKU-region's P90 forecast, which should cover its own demand about nine months "
               "in ten. The totals here are sums of those item-level P90 plans, which is not the P90 of the total: in the "
               "backtest the summed P90 was above total demand in all 57 months, by a median 41%, so group totals "
               "overstate the safety stock a pooled plan needs.")
    fc = filtered(d["forecast"])
    months = sorted(d["forecast"].month.unique())  # the common horizon, so a later launch keeps its calendar dates
    n = st.select_slider("Months ahead", options=[3, 6, 12, 19], value=6)
    level = st.radio("Group by", ["family", "sku", "region"], horizontal=True, format_func=str.title)
    w = fc[fc.month.isin(months[:n])]
    t = w.groupby(level).agg(P50=("P50", "sum"), P90=("P90", "sum"), revenue_P90=("revenue_p90_usd", "sum")).reset_index()
    t["safety stock (P90 − P50)"] = t.P90 - t.P50
    t = t.sort_values("P90", ascending=False)
    k = st.columns(3)
    k[0].metric(f"P50 demand, next {n} months", fmt_compact(t.P50.sum()))
    k[1].metric("Sum of item-level P90 plans", fmt_compact(t.P90.sum()))
    k[2].metric("Safety stock (sum of P90 − P50)", fmt_compact(t.P90.sum() - t.P50.sum()))
    mm = w.groupby("month")[["P50", "P90"]].sum().reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=month_dt(mm.month), y=mm.P50, name="P50 (expected)", marker=dict(color=c["s1"], cornerradius=4)))
    fig.add_trace(go.Bar(x=month_dt(mm.month), y=mm.P90, name="Sum of item-level P90s", marker=dict(color=c["s2"], cornerradius=4)))
    style(fig, height=300, ytitle="units")
    fig.update_layout(barmode="group")
    compact_ticks(fig, float(mm.P90.max()) if len(mm) else 0)
    show(fig, table=mm, key="pp_months")
    st.dataframe(t, width="stretch", hide_index=True)
    st.download_button("Download this plan (CSV)", t.to_csv(index=False).encode(), file_name=f"procurement_p90_{level}_{n}m.csv")


# ======================================================================= 9. Exceptions
def exceptions():
    d = data()
    st.title("Exceptions for planners")
    st.caption(scope_note() + " Series that need a planner's attention, most severe first.")
    prof = filtered(d["profiles"])
    fc = filtered(d["forecast"])
    rows = []
    for r in prof[prof.lost_account == True].itertuples():
        rows.append(("serious", "Lost account", r.sku, r.region, r.customer, f"No orders since {r.last_order_month}; forecast set to zero"))
    sh = fc[fc.rule.str.contains("customer shutdown", na=False)].groupby(["sku", "region", "customer"]).P50.sum().reset_index()
    for r in sh.itertuples():
        rows.append(("serious", "Customer shutdown Jul–Aug 2027", r.sku, r.region, r.customer, f"Forecast cut to {r.P50:,.0f} units over the two months"))
    for r in prof[prof.lifecycle_status == "Planned Launch"].itertuples():
        rows.append(("warning", "New launch, no history", r.sku, r.region, r.customer, f"Launch {r.launch}; forecast from {r.replaces}, wide P10–P90"))
    for r in prof[prof.lifecycle_status == "EOL Announced"].drop_duplicates("sku").itertuples():
        rows.append(("warning", "End of life", r.sku, "all", "", f"Forecast zero after {r.end_of_life}"))
    chg = prof[(prof.forecast_vs_last12_pct.abs() >= 30) & (prof.demand_last12 >= 120) & (prof.lost_account != True)]
    for r in chg.itertuples():
        rows.append(("warning", "Large change vs last 12 months", r.sku, r.region, r.customer, f"{r.forecast_vs_last12_pct:+.0f}% next 12 months"))
    unc = prof[(prof.forecast_p90_19m >= 3 * prof.forecast_p50_19m) & (prof.forecast_p50_19m > 50)]
    for r in unc.itertuples():
        rows.append(("warning", "Very wide range", r.sku, r.region, r.customer, f"P90 is {r.forecast_p90_19m / r.forecast_p50_19m:.1f}× P50"))
    an = filtered(d["anomalies"])
    rec = an[(an.month >= "2026-05") & (an.kind == "outlier")]
    for r in rec.itertuples():
        rows.append(("good", "Recent outlier (kept)", r.sku, r.region, r.customer, f"{r.month}: {r.reason}"))
    if not rows:
        st.info("No exceptions for this selection.")
        return
    t = pd.DataFrame(rows, columns=["severity", "exception", "sku", "region", "customer", "detail"])
    order = {"critical": 0, "serious": 1, "warning": 2, "good": 3}
    t = t.sort_values("severity", key=lambda s: s.map(order))
    label = {"serious": "serious", "warning": "check", "good": "info", "critical": "critical"}
    t.insert(0, "status", [f"{STATUS[s][1]} {label[s]}" for s in t.severity])
    k = st.columns(3)
    k[0].metric("Serious", int((t.severity == "serious").sum()))
    k[1].metric("To check", int((t.severity == "warning").sum()))
    k[2].metric("For information", int((t.severity == "good").sum()))
    st.dataframe(t.drop(columns="severity"), width="stretch", hide_index=True)


# ======================================================================= 10. Macro lead/lag
def macro_leads():
    d = data()
    c = colors()
    st.title("Macro indicators: what leads demand")
    st.caption("Spearman correlation between each family's year-on-year demand growth and each indicator's year-on-year "
               "change, with the indicator leading by 1–6 months. Product filters do not apply here.")
    g = d["macro_grid"]
    period = st.radio("Period", ["2020_22", "2023_26"], horizontal=True,
                      format_func=lambda p: {"2020_22": "2020–2022 (includes COVID)", "2023_26": "2023 – Oct 2026"}[p])
    lead = st.select_slider("Indicator leads demand by (months)", options=["best", 1, 2, 3, 4, 5, 6], value="best")
    col = f"rho_{period}"
    if lead == "best":
        t = g.loc[g.groupby(["family", "indicator"])[col].apply(lambda s: s.abs().idxmax())]
    else:
        t = g[g.lead_months == lead]
    z = t.pivot(index="family", columns="indicator", values=col)
    leads = t.pivot(index="family", columns="indicator", values="lead_months")
    short = {"Auto_Production_YoY_Pct": "Auto production", "EV_Adoption_Index": "EV adoption", "Fuel_Price_Index": "Fuel price",
             "ISM_Manufacturing_PMI": "PMI", "Industrial_Util_Rate_Pct": "Capacity util.", "New_Vehicle_Orders_Index": "Vehicle orders",
             "Raw_Material_Cost_Index": "Raw materials", "Vehicle_Inventory_Days": "Inventory days"}
    vals = z.to_numpy()
    strongest = np.nanargmax(np.abs(vals), axis=1)
    text = [[(f"{v:+.2f}" + (f" · lead {int(leads.iloc[i, j])}" if lead == "best" else "")) if j == strongest[i] else ""
             for j, v in enumerate(row)] for i, row in enumerate(vals)]
    custom = np.array([[int(leads.iloc[i, j]) for j in range(vals.shape[1])] for i in range(vals.shape[0])])
    fig = go.Figure(go.Heatmap(
        z=vals, x=[short.get(x, x) for x in z.columns], y=z.index, zmin=-1, zmax=1, zmid=0,
        colorscale=[[0, c["neg"]], [0.5, c["mid"]], [1, c["pos"]]], xgap=2, ygap=2,
        text=text, texttemplate="%{text}", textfont=dict(size=11, color="#0b0b0b"), customdata=custom,
        colorbar=dict(title=dict(text="ρ"), tickvals=[-1, -0.5, 0, 0.5, 1], outlinewidth=0),
        hovertemplate="%{y} × %{x}<br><b>ρ = %{z:+.2f}</b>, indicator leads by %{customdata} months<extra></extra>"))
    style(fig, height=420, legend=False, hover="closest")
    fig.update_xaxes(side="top", tickangle=0, tickfont=dict(color=c["ink2"]))
    fig.update_yaxes(showgrid=False, tickfont=dict(color=c["ink2"]), autorange="reversed")
    show(fig, table=t, key="mc_heat", caption="Each family's strongest indicator is labelled; hover or open the table for every cell.")
    st.markdown("**Strongest indicator per family, chosen on 2020–22 and checked on 2023–26**")
    st.dataframe(d["macro_best"], width="stretch", hide_index=True)
    st.caption("Two links hold: auto production for Chassis & Structural, new vehicle orders for Hydraulic Systems. "
               "The model uses every indicator's change rather than one fixed lead.")
    with st.expander("Indicator values (cleaned), including the forecast window"):
        mac = d["macro"]
        ind = st.selectbox("Indicator", [x for x in mac.columns if x != "Date"])
        fig = go.Figure(go.Scatter(x=month_dt(mac.Date), y=mac[ind], mode="lines", line=dict(color=c["s1"], width=2),
                                   hovertemplate="<b>%{y:.1f}</b><extra></extra>"))
        fig.add_vline(x=pd.Timestamp("2026-11-01"), line_width=1, line_color=c["muted"])
        style(fig, height=260, legend=False)
        show(fig, table=mac[["Date", ind]], key="mc_ind")
        st.dataframe(d["macro_fixes"], width="stretch", hide_index=True)


# ======================================================================= 11. Data download
def downloads():
    d = data()
    st.title("Data download")
    st.caption(scope_note() + " Every file is a pipeline output, cut to the current filters where it has those columns.")
    sets = [("Clean history (month × SKU × region)", filtered(d["history"]), "history_clean.csv"),
            ("Forecast with P10/P50/P90 and revenue", filtered(d["forecast"]), "forecast.csv"),
            ("Anomaly register", filtered(d["anomalies"]), "anomaly_register.csv"),
            ("Series profiles", filtered(d["profiles"]), "series_profile.csv"),
            ("Backtest predictions (official windows)", filtered(d["backtest"]), "backtest_predictions.csv"),
            ("Data-quality checks", d["dq_issues"], "data_quality_issues.csv")]
    for name, df, fname in sets:
        a, b = st.columns([3, 1])
        a.markdown(f"**{name}** · {len(df):,} rows")
        b.download_button("Download CSV", df.to_csv(index=False).encode(), file_name=fname, key=f"dl_{fname}")
    sub = d["forecast"][["month", "sku", "region", "P50"]].rename(
        columns={"month": "Date", "sku": "SKU_ID", "region": "Region", "P50": "Units_Sold_Forecast"})
    st.download_button("Download the submission file (all 58,219 rows)", sub.to_csv(index=False).encode(),
                       file_name="submission.csv", key="dl_sub")

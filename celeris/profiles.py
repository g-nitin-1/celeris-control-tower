"""One row per SKU-region series: attributes, lifecycle, history coverage, intermittency class,
ordering cadence, account switches, lost accounts and the 19-month forecast. Read by the Demand
explorer, Lifecycle and Exception views."""
import warnings

import numpy as np
import pandas as pd

from . import classical
from .data import FIRST, LAST


def build(panel, master, test, forecast_detail=None):
    months = pd.period_range(FIRST, LAST, freq="M")
    piv = panel.pivot(index="month", columns=["sku", "region"], values="demand").reindex(months)
    A = piv.to_numpy(float)
    latest = panel.sort_values("month").groupby(["sku", "region"]).tail(1).set_index(["sku", "region"]).reindex(piv.columns)
    known = np.isfinite(A)
    first_i = np.argmax(known, axis=0)
    last_i = len(A) - 1 - np.argmax(known[::-1], axis=0)
    span = last_i - first_i + 1
    W = A[-24:]
    obs, nz = np.isfinite(W).sum(0), (W > 0).sum(0)
    adi = np.where(nz > 0, obs / np.maximum(nz, 1), np.nan)
    pos = np.where(W > 0, W, np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        cv2 = (np.nanstd(pos, axis=0, ddof=1) / np.nanmean(pos, axis=0)) ** 2
    sbc = np.select([nz == 0, obs < 12, (adi < 1.32) & (cv2 < 0.49), (adi >= 1.32) & (cv2 < 0.49), (adi < 1.32) & (cv2 >= 0.49)],
                    ["no demand", "too short", "smooth", "intermittent", "erratic"], "lumpy")
    cycle = classical.order_phases(A)[0]
    r12 = A[-12:]
    rate12 = np.where(np.isfinite(r12).sum(0) > 0, ((r12 > 0) & np.isfinite(r12)).sum(0) / np.maximum(np.isfinite(r12).sum(0), 1), np.nan)
    cadence = np.select([np.isfinite(A[-36:]).sum(0) < 24, cycle == 2, cycle == 3, cycle == 6, rate12 >= 0.9],
                        ["too short", "every 2 months", "every 3 months", "every 6 months", "monthly"], "irregular")
    pos_all = A > 0
    last_pos = np.where(pos_all.any(0), len(A) - 1 - np.argmax(pos_all[::-1], axis=0), -1)
    zero_run = ((A == 0) & (np.arange(len(A))[:, None] > last_pos)).sum(0)
    srt = panel.sort_values("month")
    custs = srt.groupby(["sku", "region"]).customer.agg(lambda s: list(dict.fromkeys(s))).reindex(piv.columns)
    switch = srt[srt.customer != srt.groupby(["sku", "region"]).customer.shift()].groupby(["sku", "region"]).month.agg(
        lambda s: str(s.iloc[1]) if len(s) > 1 else "").reindex(piv.columns)
    sku = piv.columns.get_level_values("sku")
    prof = pd.DataFrame({
        "sku": sku, "region": piv.columns.get_level_values("region"),
        "family": latest.family.to_numpy(), "business_unit": latest.business_unit.to_numpy(),
        "sku_description": latest.sku_description.to_numpy(), "powertrain": latest.powertrain.to_numpy(),
        "channel": latest.channel.to_numpy(), "customer": latest.customer.to_numpy(),
        "lifecycle_status": sku.map(master.Lifecycle_Status), "launch": sku.map(master.Launch_Date),
        "end_of_life": sku.map(master.EOL_Date), "replaces": sku.map(master.Replaces_SKU),
        "first_month": months[first_i].astype(str), "last_month": months[last_i].astype(str),
        "months_known": known.sum(0), "months_missing_in_span": span - known.sum(0),
        "zero_order_months": (A == 0).sum(0), "zero_share_pct": np.round(100 * (A == 0).sum(0) / np.maximum(known.sum(0), 1), 1),
        "demand_last12": np.round(np.nansum(A[-12:], axis=0), 0), "mean_last12": np.round(classical.column_means(A[-12:]), 1),
        "intermittency_class": sbc, "adi": np.round(adi, 2), "cv2": np.round(cv2, 2), "cadence": cadence,
        "previous_customer": [c[-2] if isinstance(c, list) and len(c) > 1 else "" for c in custs],
        "account_switch_month": switch.fillna("").to_numpy(),
        "last_order_month": [str(months[i]) if i >= 0 else "" for i in last_pos],
        "lost_account": zero_run >= 10, "months_without_order": zero_run,
    })
    keys = set(zip(test.SKU_ID, test.Region))
    prof["in_test"] = [k in keys for k in zip(prof.sku, prof.region)]
    new = test[~test.set_index(["SKU_ID", "Region"]).index.isin(piv.columns)].drop_duplicates(["SKU_ID", "Region"])
    if len(new):
        add = pd.DataFrame({"sku": new.SKU_ID, "region": new.Region, "family": new.Product_Family,
                            "business_unit": new.Business_Unit, "sku_description": new.SKU_Description,
                            "powertrain": new.SKU_ID.map(master.Powertrain_Application), "channel": new.Sales_Channel,
                            "customer": new.Customer_Name, "lifecycle_status": new.SKU_ID.map(master.Lifecycle_Status),
                            "launch": new.SKU_ID.map(master.Launch_Date), "end_of_life": new.SKU_ID.map(master.EOL_Date),
                            "replaces": new.SKU_ID.map(master.Replaces_SKU), "intermittency_class": "no history",
                            "cadence": "no history", "in_test": True, "lost_account": False})
        prof = pd.concat([prof, add], ignore_index=True)
    if forecast_detail is not None:
        # Next 12 months on the calendar (Nov 2026 - Oct 2027), so a later launch is not shifted forward.
        next12 = {str(LAST + h) for h in range(1, 13)}
        fd = forecast_detail.assign(next12=forecast_detail.P50.where(forecast_detail.Date.astype(str).isin(next12), 0))
        f = fd.groupby(["SKU_ID", "Region"]).agg(forecast_p50_19m=("P50", "sum"), forecast_p10_19m=("P10", "sum"),
                                                 forecast_p90_19m=("P90", "sum"), forecast_next12=("next12", "sum"))
        prof = prof.merge(f, left_on=["sku", "region"], right_index=True, how="left")
        prof["forecast_vs_last12_pct"] = np.round(100 * (prof.forecast_next12 / prof.demand_last12.replace(0, np.nan) - 1), 1)
    return prof

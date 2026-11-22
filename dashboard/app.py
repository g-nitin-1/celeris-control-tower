"""Celeris demand planning control tower.

    streamlit run dashboard/app.py

Reads the pipeline outputs in outputs/ (python3 run_pipeline.py). One set of filters in the
sidebar applies to every view, in both the training-data and the prediction sections.
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Celeris demand control tower", page_icon="📦", layout="wide")

import views  # noqa: E402
from common import sidebar_filters  # noqa: E402

pages = {
    "Overview": [st.Page(views.executive, title="Executive overview", url_path="overview", default=True)],
    "Training data": [
        st.Page(views.data_health, title="Data health", url_path="data-health"),
        st.Page(views.demand_explorer, title="Demand explorer", url_path="demand"),
        st.Page(views.anomaly_monitor, title="Anomaly monitor", url_path="anomalies"),
        st.Page(views.stockouts, title="Stockouts & lost sales", url_path="stockouts"),
        st.Page(views.macro_leads, title="Macro lead/lag", url_path="macro"),
    ],
    "Prediction": [
        st.Page(views.forecast_accuracy, title="Forecast & accuracy", url_path="forecast"),
        st.Page(views.procurement, title="Procurement plan (P90)", url_path="procurement"),
        st.Page(views.lifecycle, title="Lifecycle", url_path="lifecycle"),
        st.Page(views.exceptions, title="Exceptions", url_path="exceptions"),
        st.Page(views.downloads, title="Data download", url_path="download"),
    ],
}
nav = st.navigation(pages)
sidebar_filters()
nav.run()

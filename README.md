# Celeris demand forecasting & planning control tower

**Live dashboard:** https://celeris-control-tower1.streamlit.app/

MKS AI/ML Hackathon, Phase 2. The pipeline cleans the raw ERP extract, separates data errors from real events, forecasts unconstrained demand for November 2026 – May 2028 with P10/P50/P90 ranges, and feeds a planner dashboard.

## Setup

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

Put the official data where the code expects it: run `unzip "student_data (6)ee1afb6.zip"` in this folder, which creates `student_data/train.csv`. The code also finds the data one folder deeper (`*/student_data/`), which is what Windows "Extract all" creates.

## Run

```bash
python3 run_pipeline.py --label v1      # everything, about 10 minutes
streamlit run dashboard/app.py          # the dashboard, at http://localhost:8501
python3 -m pytest -q                    # 20 checks on cleaning, forecast, backtest and tables
```

`run_pipeline.py` runs these steps:

1. Cleans the history.
2. Writes the anomaly register and the data-quality report.
3. Cleans and screens the macro indicators.
4. Runs the official backtest.
5. Builds the forecast and checks it against `test.csv`.
6. Writes the tables the dashboard reads.

`--skip-backtest --skip-forecast` rebuilds only the data tables, in about 20 seconds.

The forecast file to submit is `outputs/forecast/submission.csv`: 58,219 rows of `Date, SKU_ID, Region, Units_Sold_Forecast`. Each build also keeps a labelled copy.

## What is where

| Path | Contents |
|---|---|
| `celeris/data.py` | Cleaning rules, with a flag for every fix. Demand is unconstrained: the stockout ledger's requested units where it has the month, otherwise shipments minus carried-in backorders. |
| `celeris/classical.py` | Baselines: trailing 12 months, seasonal naïve, seasonal blend, order cycle, and Croston, SBA and TSB. |
| `celeris/gbm.py` | Global LightGBM model: an L1 model and a Tweedie model averaged, with macro-indicator features and P10/P90 quantile models. |
| `celeris/backtest.py` | Rolling-origin backtests: three 19-month windows that start in November, like the real forecast. Also the blend and level anchor. |
| `celeris/forecast.py` | The final forecast plus business rules: end of life, lost accounts, launches from predecessors, the Orion shutdown. |
| `celeris/anomalies.py`, `quality.py`, `profiles.py`, `export.py` | Anomaly register, data-quality report, series profiles and dashboard tables. |
| `dashboard/` | Streamlit app. Five required views and six optional ones, with one set of filters (family, SKU, region, channel, customer) shared by every view except Data health and Macro lead/lag, which are global. |
| `outputs/` | Everything the pipeline writes. The dashboard reads only these files. |
| `analysis.txt` | Findings, method and backtest results. |
| `tests/` | pytest checks. |

## Method in brief

- **Cleaning.** Repeated loads, seven date formats, label variants and blank regions are fixed. So are quantities in packs of ten, sign flips and quantities typed ten or a hundred times too large; the stockout ledger confirms these. Price and currency errors are corrected. Missing months stay missing, not zero.
- **Model.**
  1. Two LightGBM models, one with an L1 loss on demand ÷ recent level and one with a Tweedie loss on raw demand, are averaged.
  2. That average is blended with the order-cycle method according to each customer's ordering rhythm.
  3. One factor anchors the overall level to the order-cycle total, because LightGBM alone carries the trend of its training period forward.
  4. Business rules: lost accounts and months after end of life go to zero, new SKUs ramp up from their predecessors, and the planned Orion shutdown is applied.
- **Backtest, pooled over the three official windows, with the business rules applied at each origin.** WAPE is 29.9% against 35.2% for the best classical method. Bias is −5.2%. P10–P90 ranges contain 79.7% of actual values. The oldest window shares no months with the splits used to choose settings; there WAPE is 33.6% against 38.8%. See "Checks after review" in analysis.txt.

## AI assistance

This project was developed with the help of AI coding assistants. OpenAI Codex wrote the first-edition benchmark script (`demand_benchmark.py`) and the first-edition analysis. Anthropic's Claude helped with the later analysis, the pipeline, the dashboard and the documentation. Every result was checked against the data.

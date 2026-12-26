# Harbor & Main — Retail Demand Forecasting & Inventory Optimization

Portfolio project for Supply Chain Analyst / Demand Planner / Inventory Analyst roles.
Story: demand forecasting → inventory policy → working-capital decision → S&OP recommendation.

## Business framing
- Company: **Harbor & Main** (fictional US general-merchandise retailer). Use this name in every
  report-facing output (README, memo, charts, Excel).
- Demand data is real: Walmart **M5 Forecasting - Accuracy** (Kaggle). Cite it as the source in
  README and `docs/methodology.md`.
- Network: 10 stores (CA, TX, WI) and one fictional DC per state (`DC_CA`, `DC_TX`, `DC_WI`).
- Audience: VP of Supply Chain. Every output must support a decision; no generic dashboards.

## Rules
- Every number in a document comes from a script output. No invented statistics.
- All constants and seeds live in `scripts/config.py`; every synthetic rule is also documented in
  `docs/assumptions.md` with a sensitivity range. Label synthetic inputs wherever they affect results.
- Fixed seed (`config.SEED`) for anything synthetic or stochastic.
- SQL (DuckDB) does loading, reshaping, joins and KPI tables (`sql/`); Python does modelling.
- Report honestly, including where sophisticated models do not beat simple ones.
- If compute forces a reduced scope, document the principled sample (e.g., all A/B + stratified C).
- Known data limits: no inventory/stockout data (zeros can be censored demand); intermittent demand.
  Days before an item-store's first price record are "not launched" and excluded from demand.

## Layout
- `data/raw/` M5 CSVs (gitignored) · `data/warehouse.duckdb` (gitignored, rebuilt)
- `data/processed/` Parquet exports · `data/synthetic/` generated cost/lead-time/capacity inputs
- `sql/01..04` warehouse SQL, run in order by `scripts/01_build_warehouse.py`
- `scripts/NN_*.py` pipeline steps, run in numeric order (02 stockout detection runs before 03
  segmentation, deliberately: segment on cleaned demand). Shared code: `common.py` (connection, time
  windows, md tables), `plot_style.py` (chart style; validated colorblind-safe palette)
- Downstream phases use `fact_demand_weekly_dc_clean.units_adj` (forecasting) and
  `fact_demand_daily_dc_clean` (simulation); the evaluation year (`common.windows`) is out of bounds for
  fitting and segmentation
- Phase 3 output for Phase 4: `forecast_selected` (selected method per segment, both years) and
  `forecast_backtest` (all models). Safety stock must use calibration-year errors only.
  `04_forecast_backtest.py --figures-only` re-renders charts without the ~12-minute rerun;
  `HM_FC_LIMIT=N` runs it on the first N series for debugging
- Phase 4: `inventory.py` holds `build_params` and the vectorised `simulate` (~1 s per year for all
  item-DCs); 05 and 06 are thin runners. Recommended policy = weekly (R, S) at CSL A 99.5% / B, C, New 99%.
  Phase 5 should use `sim_results` (calibration year to choose, evaluation year to report)
- Phase 5: PuLP 2.x + HiGHS (`highspy`); PuLP 4.x has a different API and no bundled solver, and
  PuLP 2.x's bundled CBC is x86-only. Report equal-service / equal-budget results by reading the
  evaluation-year frontier, not the calibration-targeted scenario (today's rule improves between years)
- Phase 6: `08_sop_capacity.py` writes `docs/sop_decision_summary.md` itself (pulls numbers from every
  phase's tables) — rerun it after any upstream change instead of editing that file
- Phase 7: `09_build_excel.py` (verify with the xlsx skill's recalc.py; Excel: write `EXP(-(z^2)/2)`, unary
  minus binds before ^) and `10_figures_and_memo.py` (memo MD + PDF, numbers from warehouse tables).
  README one-minute table is hand-written from the profiles: update it if results change
- `docs/` assumptions, data dictionary, methodology, memo; `docs/images/` charts

## Run
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/00_download_data.py   # Zenodo mirror, MD5-verified
.venv/bin/python scripts/01_build_warehouse.py
```
macOS: LightGBM needs `brew install libomp`. Use Python 3.12 (3.15 lacks wheels).

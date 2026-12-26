# Harbor & Main — Retail Demand Forecasting & Inventory Optimization

End-to-end supply chain planning analysis on **real retail demand** (Walmart M5, 30,490 item-store
series), taken from raw data to a decision: **forecast → inventory policy → working capital → S&OP**.

**The business problem.** Harbor & Main (a fictional US general-merchandise retailer: 10 stores in CA,
TX and WI, one regional DC per state) has the classic paradox: inventory is high, yet service is below
the 97% fill target. Before the next planning cycle the VP of Supply Chain asked four questions. The
answers are below.

## One-minute answer

| VP's question | Answer | Evidence |
|---|---|---|
| **1. How accurate is current planning, and what forecasting approach should each segment use?** | Today's 8-week moving average has **25.1% WAPE** (weekly, item × DC). A method chosen per segment cuts that to **21.8%** (−13%): LightGBM for most segments, the moving average where it is as good (CX), and simple exponential smoothing for CZ and intermittent items. Croston/SBA/TSB did **not** beat simple smoothing, even on intermittent items. | [Forecast profile](docs/forecast_profile.md) |
| **2. What safety stock, reorder points and service levels should each segment have?** | Weekly order-up-to policy, with safety stock sized from **forecast error** (not demand variance) plus lead-time variability. Cost-optimal targets are high for every class (A 99.5%, B/C 99% cycle service) because a lost sale costs 30–42% of price and a week of holding costs about 0.5%. In a day-by-day replay, fill rises **95.3% → 98.8%** on about the same inventory (+1%), and total cost falls **36%**. | [Simulation profile](docs/simulation_profile.md) |
| **3. How much inventory can be released at the same or better service?** | **$0.52M (43%)** at today's fill rate, or **98.7% fill on today's budget**. The 97% target needs $0.81M (−33%). This comes from a PuLP multiple-choice-knapsack allocation over 9,103 item-DCs, scored on a year it never saw. | [Optimisation profile](docs/optimization_profile.md) |
| **4. Can the DCs handle the plan through peak, and what should S&OP decide?** | Against capacity sized on last year's volume, the plan breaches capacity in **39 DC-weeks**. A least-cost LP covers this with pre-build plus temporary labour for about **$16K/yr**. The **Midwest DC runs at 99% utilisation**: structural, not peak, so it needs a capacity review. | [S&OP decision summary](docs/sop_decision_summary.md) |

The one-page **[executive memo (PDF)](docs/executive_memo.pdf)** turns this into four decisions for
the VP.

![Efficient frontier](docs/images/efficient_frontier.png)

## Why the numbers can be trusted

- **No look-ahead.** Segments, forecast-method choice, safety-stock errors, service targets and budget
  allocations are all set on a *calibration year*. Every reported result comes from the following
  *evaluation year*, which none of them saw.
- **Censored demand handled.** M5 has no inventory data, so a zero can mean "no demand" or "no
  stock". Store closures, pre-launch days, suspected stockouts and out-of-assortment periods are
  detected statistically. Without this cleaning, 20% of item-DCs would be classed as more volatile
  than they are.
- **Simulated, not just formula-based.** Policies are compared in a day-by-day, lost-sales replay
  of all 9,147 item-DCs, with random lead times (the same draws for every policy). The optimisation
  uses those simulated outcomes as its inputs.
- **Honest negatives reported.**
  - Croston-type methods lose to simple smoothing.
  - Segment-level service targets barely beat one uniform target.
  - The item-level optimiser overfits slightly (a 97% target delivers 96.2% out of sample).
  - The data contradicts the brief's "excess on slow movers": the excess sits in short-lead-time
    Foods.
- **Every number is generated.** All profiles, the S&OP summary and the memo are written by the
  scripts from warehouse tables. Every synthetic assumption has a sensitivity range.

| | |
|---|---|
| ![Current vs proposed](docs/images/simulation_current_vs_proposed.png) | ![Forecast accuracy](docs/images/forecast_accuracy_by_segment.png) |
| ![Stockouts by velocity](docs/images/stockout_by_velocity.png) | ![DC capacity](docs/images/dc_capacity_vs_plan.png) |

## Approach

| # | Phase | Method | Script | Output |
|---|---|---|---|---|
| 1 | Data foundation | DuckDB SQL: load, wide → long (59M rows), launch rule, weekly planning tables, 18 data-quality checks | `01_build_warehouse.py`, `sql/01–04` | [data profile](docs/data_profile.md) |
| 2a | Censored demand | Store-closure detection; zero-run test p0^L < 10⁻⁴ against each item-store's own baseline; imputation | `02_stockout_detection.py` | [stockout profile](docs/stockout_profile.md) |
| 2b | Segmentation | ABC (value) × XYZ (CV) × Syntetos–Boylan demand pattern at item × DC | `03_segmentation.py` | [segmentation profile](docs/segmentation_profile.md) |
| 3 | Forecasting | 9 models (naive, seasonal naive, moving average, SES, damped ETS, Croston, SBA, TSB, global LightGBM); 26 rolling origins over 2 years; WAPE, bias, MASE, FVA; method selection by segment; price-leak ablation | `04_forecast_backtest.py` | [forecast profile](docs/forecast_profile.md) |
| 4 | Inventory policy | (R, S) with forecast-error safety stock; service levels from the cost trade-off; vectorised day-by-day simulation; attribution of the gain; sensitivity | `05_inventory_policy.py`, `06_simulation.py` | [simulation profile](docs/simulation_profile.md) |
| 5 | Working capital | Multiple-choice knapsack (PuLP + HiGHS), item and segment level; efficient frontier | `07_budget_optimization.py` | [optimisation profile](docs/optimization_profile.md) |
| 6 | S&OP | Monthly demand vs. supply vs. capacity per DC; least-cost lever LP (pre-build / temporary capacity / transfer) | `08_sop_capacity.py` | [S&OP summary](docs/sop_decision_summary.md) |
| 7 | Business outputs | Formula-driven Excel model (calculator, scenarios, Solver allocation); executive memo | `09_build_excel.py`, `10_figures_and_memo.py` | [Excel](excel/inventory_policy_model.xlsx), [memo](docs/executive_memo.pdf) |

Full detail: [methodology](docs/methodology.md) · [assumptions](docs/assumptions.md) ·
[data dictionary](docs/data_dictionary.md).

## Data: real vs. synthetic

- **Real:** daily unit sales, weekly prices and the event/SNAP calendar from
  **M5 Forecasting - Accuracy** (Walmart): 3,049 items, 10 stores, 1,941 days (2011-01-29 to
  2016-05-22). Source: [Kaggle](https://www.kaggle.com/c/m5-forecasting-accuracy/). The files are
  downloaded from a checksum-verified [Zenodo mirror](https://zenodo.org/records/12636070) of the
  competition zip, and the counts are cross-checked against the organisers' M5 Competitors Guide.
  Presented under the fictional name Harbor & Main.
- **Synthetic (seeded, labelled wherever they affect results):** item cost and margin, supplier and
  DC→store lead times, holding / order / stockout costs, DC capacity, the "current" planner rule, and
  the service target. All values and sensitivity ranges are in
  [`docs/assumptions.md`](docs/assumptions.md) and `scripts/config.py`.

## Excel model

[`excel/inventory_policy_model.xlsx`](excel/inventory_policy_model.xlsx) has 574 live formulas and
no pasted results.

- A safety stock / reorder point / EOQ **calculator**, reconciled to the pipeline.
- A **scenario** sheet (service targets × cost assumptions, analytic normal-loss model).
- An Excel **Solver** budget allocation on 40 representative SKUs (200 binary variables, pre-loaded).
  It reproduces the PuLP optimum to within 0.0001 units.

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/00_download_data.py       # M5 zip from Zenodo, MD5-verified (~48 MB)
.venv/bin/python scripts/01_build_warehouse.py     # ~30 s
.venv/bin/python scripts/02_stockout_detection.py  # ~15 s
.venv/bin/python scripts/03_segmentation.py
.venv/bin/python scripts/04_forecast_backtest.py   # ~12 min on a 10-core laptop
.venv/bin/python scripts/05_inventory_policy.py
.venv/bin/python scripts/06_simulation.py          # ~15 s incl. sensitivity runs
.venv/bin/python scripts/07_budget_optimization.py # ~40 s (34 MIP solves)
.venv/bin/python scripts/08_sop_capacity.py
.venv/bin/python scripts/09_build_excel.py
.venv/bin/python scripts/10_figures_and_memo.py
```

Notes:
- Use **Python 3.12**; newer interpreters lacked wheels for some packages at build time.
- On macOS, LightGBM needs `brew install libomp`.
- PuLP is pinned to 2.x and solved with HiGHS (`highspy`); PuLP 4.x changed its API.
- Optional: LibreOffice recalculates the workbook to cache formula values (Excel recalculates on open).
- Everything is seeded; a full rerun from the raw CSVs reproduces every number.

## Repository

```
├── scripts/      pipeline (run in numeric order); config.py holds every constant and seed
├── sql/          DuckDB warehouse SQL
├── docs/         methodology, assumptions, data dictionary, auto-generated profiles, memo, S&OP summary
│   └── images/   charts (one colourblind-safe style)
├── excel/        inventory_policy_model.xlsx
└── data/         raw/ (downloaded), warehouse.duckdb and processed/ (rebuilt), synthetic/
```

**Stack:** Python 3.12, DuckDB, pandas, statsmodels, LightGBM, PuLP + HiGHS, SciPy, matplotlib,
openpyxl, ReportLab.

## Limitations

- Costs, lead times and capacity are assumptions. Dollar figures show direction and scale, not a budget.
- The stocking point is the DC echelon. Store-level inventory and case packs are not modelled.
- Stockout detection is statistical. Lost demand is an estimate (4.2%, range 2.8–5.6% of units).
- Forecasts and policies are evaluated on one holdout year; a second holdout year would strengthen
  the conclusions.

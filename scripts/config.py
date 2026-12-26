"""Central configuration for the Harbor & Main forecasting & inventory project.

Every path, constant and random seed used by the pipeline lives here.
Synthetic assumptions (costs, lead times, DC capacity, current-policy rule) are
added in the phase that first uses them and are mirrored in docs/assumptions.md.

Paths can be overridden with environment variables (used for testing the
pipeline on a small fixture without touching the real warehouse):
    HM_RAW_DIR, HM_WAREHOUSE, HM_PROCESSED_DIR, HM_DOCS_DIR
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"
RAW_DIR = Path(os.environ.get("HM_RAW_DIR", ROOT / "data" / "raw"))
PROCESSED_DIR = Path(os.environ.get("HM_PROCESSED_DIR", ROOT / "data" / "processed"))
SYNTHETIC_DIR = ROOT / "data" / "synthetic"
WAREHOUSE = Path(os.environ.get("HM_WAREHOUSE", ROOT / "data" / "warehouse.duckdb"))
DOCS_DIR = Path(os.environ.get("HM_DOCS_DIR", ROOT / "docs"))
IMAGES_DIR = DOCS_DIR / "images"
EXCEL_DIR = ROOT / "excel"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 20240501  # single global seed for anything synthetic or stochastic

# --------------------------------------------------------------------------
# Real data: M5 Forecasting - Accuracy (Walmart), Kaggle
# --------------------------------------------------------------------------
DATA_SOURCE = "M5 Forecasting - Accuracy (Walmart), Kaggle: https://www.kaggle.com/c/m5-forecasting-accuracy/"
# Kaggle requires an account; this public mirror (CC-BY-4.0) holds the identical
# competition zip. scripts/00_download_data.py verifies the MD5 before extracting.
MIRROR_URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
MIRROR_RECORD = "https://zenodo.org/records/12636070"
MIRROR_ZIP = "m5-forecasting-accuracy.zip"
MIRROR_MD5 = "86f57416a314197f40a17cc6fc60cbb4"
RAW_FILES = {
    "calendar": "calendar.csv",
    "sell_prices": "sell_prices.csv",
    "sales": "sales_train_evaluation.csv",
}

# Column contracts. The build fails loudly if a file does not match.
CALENDAR_COLUMNS = [
    "date", "wm_yr_wk", "weekday", "wday", "month", "year", "d",
    "event_name_1", "event_type_1", "event_name_2", "event_type_2",
    "snap_CA", "snap_TX", "snap_WI",
]
SELL_PRICES_COLUMNS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]
SALES_ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

# --------------------------------------------------------------------------
# Business framing (fictional company, real demand)
# --------------------------------------------------------------------------
COMPANY = "Harbor & Main"

# One fictional regional distribution center per state replenishes its stores.
DC_BY_STATE = {"CA": "DC_CA", "TX": "DC_TX", "WI": "DC_WI"}
DC_NAMES = {  # report-facing labels (fictional)
    "DC_CA": "West DC (California)",
    "DC_TX": "South DC (Texas)",
    "DC_WI": "Midwest DC (Wisconsin)",
}

# --------------------------------------------------------------------------
# Planning calendar
# --------------------------------------------------------------------------
# Weekly buckets follow the retailer fiscal week (wm_yr_wk, Saturday-Friday).
# Only complete 7-day weeks enter the weekly planning tables.
DAYS_PER_WEEK = 7

# Time windows (counted in complete fiscal weeks back from the end of history).
#   evaluation year: the final EVAL_WEEKS weeks, reserved for forecast backtesting
#                    and the inventory simulation; never used to fit or segment.
#   segmentation:    the SEGMENT_WEEKS weeks immediately before the evaluation year
#                    (what a planner would know at the start of the evaluation year).
EVAL_WEEKS = 52
SEGMENT_WEEKS = 52

# --------------------------------------------------------------------------
# Phase 2a — store closures and stockout (censored demand) detection
# --------------------------------------------------------------------------
# A store-day is "closed" when total store units < this share of the store's
# median daily units (catches Christmas and one-off closures; the next-lowest
# day in the data is ~12% of median, so 5% is a clean break).
STORE_CLOSED_SHARE = 0.05

# A run of L consecutive zero-sale days for an item-store is flagged when
# p0 ** L < STOCKOUT_ALPHA, where p0 is the smoothed share of zero-sale days
# in the baseline window before the run: p0 = (zeros + 0.5) / (days + 1).
STOCKOUT_ALPHA = 1e-4
STOCKOUT_ALPHA_SENSITIVITY = [1e-2, 1e-3, 1e-4, 1e-5]
BASELINE_DAYS = 56          # baseline window length (open days) before the run
MIN_BASELINE_DAYS = 28      # fewer pre-run days -> use the window after the run
# Flagged runs up to this length are stockouts (demand imputed at the baseline
# rate); longer flagged runs are treated as out of assortment (days excluded).
MAX_STOCKOUT_DAYS = 56

# --------------------------------------------------------------------------
# Phase 2b — segmentation (item x DC, segmentation window)
# --------------------------------------------------------------------------
ABC_CUTOFFS = (0.80, 0.95)          # cumulative demand-value share: A <= 80%, B <= 95%, C rest
XYZ_CUTOFFS = (0.5, 1.0)            # CV of weekly demand: X < 0.5, Y < 1.0, Z >= 1.0
SB_ADI_CUTOFF = 1.32                # Syntetos-Boylan: average demand interval (weeks)
SB_CV2_CUTOFF = 0.49                # Syntetos-Boylan: squared CV of non-zero demand sizes
MIN_SEGMENT_WEEKS = 26              # fewer active weeks in the window -> "new / insufficient history"

# --------------------------------------------------------------------------
# Phase 3 — forecast backtest (item x DC x week, stockout-adjusted demand)
# --------------------------------------------------------------------------
# Rolling origin: every ORIGIN_STEP weeks a forecast is made for the next
# HORIZON weeks, so each target week is forecast exactly once per year at h=1..4.
# Calibration year (= segmentation window): choose method per segment and
# measure forecast error. Evaluation year: confirm out of sample.
HORIZON = 4
ORIGIN_STEP = 4
MA_WEEKS = 8                     # "current planner" moving average
MIN_FIT_WEEKS = 10               # fewer observations -> ETS falls back to the moving average
CROSTON_ALPHA = 0.1              # Croston / SBA smoothing constant (literature default)
TSB_ALPHA, TSB_BETA = 0.1, 0.1   # TSB demand-size and probability smoothing
LGBM_TRAIN_WEEKS = 104           # training origins drawn from the 2 years before each backtest origin
LGBM_TRAIN_ORIGIN_STEP = 2       # use every 2nd week as a training origin
LGBM_PARAMS = dict(
    objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    n_estimators=400, verbose=-1,
)
# Method selection (calibration year): among models within FVA_TOLERANCE_PP WAPE
# points of the best, with |bias| <= BIAS_LIMIT, choose the simplest.
FVA_TOLERANCE_PP = 1.0
BIAS_LIMIT = 0.05
# A series is persistently biased when its bias over a year exceeds this share of its demand.
# (A cumulative tracking signal over 52 weeks breaches +/-4 even for unbiased forecasts.)
SERIES_BIAS_LIMIT = 0.20
MODEL_ORDER = ["naive", "seasonal_naive", "ma8", "ses", "croston", "sba", "tsb", "ets_damped", "lightgbm"]
MODEL_LABELS = {
    "naive": "Naive (last week)", "seasonal_naive": "Seasonal naive (52 wk)",
    "ma8": "8-week moving average (current)", "ses": "Simple exp. smoothing",
    "croston": "Croston", "sba": "SBA", "tsb": "TSB", "ets_damped": "ETS damped trend",
    "lightgbm": "LightGBM (global)",
}

# --------------------------------------------------------------------------
# Phase 4 — SYNTHETIC LAYER (costs, lead times, current policy). All seeded.
# Every value is documented in docs/assumptions.md with a sensitivity range.
# --------------------------------------------------------------------------
SERVICE_TARGET_FILL = 0.97        # VP's stated fill-rate target (business assumption)

# Unit cost = price x (1 - margin); margin = category margin + item noise ~ U(-MARGIN_NOISE, +MARGIN_NOISE)
CATEGORY_MARGIN = {"FOODS": 0.30, "HOUSEHOLD": 0.38, "HOBBIES": 0.42}
MARGIN_NOISE = 0.05
HOLDING_RATE = 0.25               # annual holding cost, share of unit cost
ORDER_COST = 2.0                  # $ marginal cost per order line (automated/EDI PO line + receiving)
# Lost sale costs the unit margin (price - cost); no extra goodwill penalty.

# Supplier -> DC lead time (days): Normal(mean, sd) per order, rounded, floored at LT_MIN_DAYS.
LEAD_TIME_DAYS = {"FOODS": (5, 1.5), "HOUSEHOLD": (10, 3.0), "HOBBIES": (14, 4.0)}
LT_MIN_DAYS = 2
DC_TO_STORE_DAYS = 2              # fixed transfer time DC -> store shelf (added to every lead time)

# Current policy (naive planner rule, same for every item):
# weekly review; order up to CURRENT_WOC_WEEKS x the 8-week moving average of SALES.
CURRENT_WOC_WEEKS = 4
CURRENT_REVIEW_WEEKS = 1

# Proposed policy: (R, S) periodic review. Two review-period regimes are simulated:
#   "weekly": R = 1 week for every item (today's cadence)
#   "cost":   R in REVIEW_OPTIONS_WEEKS minimising ordering + cycle-stock + safety-stock holding cost
#             (an EOQ-style rule that also charges the extra safety stock of a longer review period;
#              evaluated at REVIEW_RULE_CSL)
REVIEW_OPTIONS_WEEKS = [1, 2, 4]
REVIEW_RULE_CSL = 0.95
REVIEW_MODES = ["weekly", "cost"]
CSL_GRID = [0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995, 0.998]   # cycle-service-level options
SIM_WARMUP_DAYS = 28              # excluded from simulation KPIs
# Service level per ABC group: the lowest CSL whose calibration-year total cost is within
# CSL_COST_TOLERANCE of that group's minimum (do not buy inventory for negligible savings).
CSL_COST_TOLERANCE = 0.005

# Sensitivity cases run by 06_simulation.py (one parameter changed at a time)
SENSITIVITY = {
    "holding_rate_15": {"HOLDING_RATE": 0.15},
    "holding_rate_35": {"HOLDING_RATE": 0.35},
    "order_cost_1": {"ORDER_COST": 1.0},
    "order_cost_5": {"ORDER_COST": 5.0},
    "lead_time_x1.5": {"LEAD_TIME_SCALE": 1.5},
    "current_woc_3": {"CURRENT_WOC_WEEKS": 3},
    "current_woc_5": {"CURRENT_WOC_WEEKS": 5},
}
LEAD_TIME_SCALE = 1.0

# --------------------------------------------------------------------------
# Phase 5 — inventory budget allocation (PuLP + HiGHS)
# --------------------------------------------------------------------------
# Choose one cycle-service level per item (or per segment) from CSL_GRID to maximise
# expected units filled within an inventory budget (multiple-choice knapsack).
# Options come from the Phase 4 simulation; chosen on the calibration year,
# scored on the evaluation year. Items with no calibration-year demand keep the
# proposed policy's "New" service level and are outside the optimisation.
FRONTIER_POINTS = 14
MIP_GAP = 1e-4
MIP_TIME_LIMIT = 120

# --------------------------------------------------------------------------
# Phase 6 — S&OP DC capacity check. SYNTHETIC (see docs/assumptions.md C1-C7).
# --------------------------------------------------------------------------
# Weekly inbound handling capacity per DC = factor x the DC's calibration-year average
# weekly receipts under today's rule (capacity was sized on last year's volume).
DC_CAPACITY_FACTOR = 1.20
SOP_SKIP_WEEKS = 4                # simulation start-up weeks excluded from the capacity view
SOP_UTILISATION_FLAG = 0.95       # a month is flagged when inbound / capacity >= this share
# Levers for weeks where planned receipts exceed capacity (capacity-constrained LP):
PREBUILD_MAX_WEEKS = 1.0          # extra stock pulled forward, capped at 1 week of the DC's average receipts (storage)
TEMP_CAPACITY_MAX_SHARE = 0.10    # temporary labour / overtime: up to +10% of weekly capacity
TEMP_CAPACITY_COST = 0.12         # $ premium per unit handled on temporary capacity
TRANSFER_COST = 0.30              # $ per unit handled at another DC and trucked to the home DC's stores
# Unmet receipts become lost sales at the DC's average unit margin.
SOP_SENSITIVITY = {
    "capacity_110": {"DC_CAPACITY_FACTOR": 1.10},
    "capacity_130": {"DC_CAPACITY_FACTOR": 1.30},
    "temp_cost_x2": {"TEMP_CAPACITY_COST": 0.24},
    "transfer_cost_x2": {"TRANSFER_COST": 0.60},
    "no_prebuild": {"PREBUILD_MAX_WEEKS": 0.0},
}

# Data dictionary

Warehouse: `data/warehouse.duckdb` (DuckDB), built by `scripts/01_build_warehouse.py` from `sql/01..04`.
Analysis-ready tables are also exported to `data/processed/<table>.parquet`.
Row counts, date ranges and data-quality results are in the auto-generated
[`data_profile.md`](data_profile.md); this file describes structure and meaning only.

**Source:** M5 Forecasting - Accuracy (Walmart), Kaggle — https://www.kaggle.com/c/m5-forecasting-accuracy/.
In report-facing outputs the retailer is the fictional **Harbor & Main**. Distribution centers are fictional.

## Conventions

| term | meaning |
|---|---|
| fiscal week (`wm_yr_wk`) | Retailer week, Saturday to Friday. All weekly tables use it. |
| launched | An item-store is launched from the first fiscal week that has a price record. Days before launch are structural zeros (item not ranged) and are excluded from all demand tables. |
| complete week | A fiscal week with all 7 days inside the sales history. Weekly tables keep complete weeks only. |
| DC | Fictional regional distribution center, one per state: `DC_CA`, `DC_TX`, `DC_WI`. |
| zero sales | Units = 0 on a launched day. May be true zero demand **or** a stockout (censored demand); M5 has no inventory data. Suspected stockouts are flagged in Phase 2, not removed here. |

## Raw layer (`sql/01_load_raw.sql`)

| table | grain | columns |
|---|---|---|
| `raw_calendar` | day | `date`, `wm_yr_wk`, `weekday`, `wday` (1 = Saturday), `month`, `year`, `d` (day key `d_1…`), `event_name_1/2`, `event_type_1/2` (Sporting, Cultural, National, Religious), `snap_CA/TX/WI` (1 = SNAP food-assistance purchases allowed that day in the state) |
| `raw_sell_prices` | item × store × week | `store_id`, `item_id`, `wm_yr_wk`, `sell_price` (USD, average for the week) |
| `raw_sales_wide` | item × store | `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, then one column per day `d_1 … d_N` with unit sales |

The build validates every header against the contract in `scripts/config.py` before loading.

## Dimensions (`sql/02_reshape_sales.sql`)

| table | grain | key columns | notes |
|---|---|---|---|
| `dim_calendar` | day | `date`, `d`, `d_num`, `wm_yr_wk`, `week_start` | adds `is_event`, `in_sales_history` (calendar extends past the last day of sales) |
| `dim_week` | fiscal week | `wm_yr_wk` | `week_start`, `week_end`, `n_days`, `is_complete`, `month_key` (YYYY-MM of the week's 4th day, used for the S&OP monthly view), `event_days`, `event_names`, `snap_days_CA/TX/WI` |
| `dim_store` | store | `store_id` | `state_id`, `dc_id` |
| `dim_item` | item | `item_id` | `dept_id`, `cat_id` (HOBBIES, FOODS, HOUSEHOLD) |
| `item_store_launch` | item × store | `item_id`, `store_id` | `launch_wm_yr_wk`, `launch_date` (first priced week) |

## Facts

| table | grain | measures | built in |
|---|---|---|---|
| `fact_sales_daily` | item × store × day (full history, incl. pre-launch) | `units`, `sell_price`, `revenue` (= units × price), `is_launched`, `price_missing`; also `dc_id`, `wm_yr_wk` | 02 (warehouse only; not exported to Parquet) |
| `fact_demand_daily_dc` | item × DC × day (launched) | `units`, `revenue`, `n_stores_active` | 03 — input to the inventory simulation |
| `fact_demand_weekly_store` | item × store × fiscal week (launched, complete weeks) | `units`, `revenue`, `sell_price` (weekly price), `zero_days`, `price_missing_days` | 03 |
| `fact_demand_weekly_dc` | item × DC × fiscal week — **planning grain** | `units`, `revenue`, `sell_price` (unit-weighted across stores), `n_stores_active` | 03 — input to segmentation and forecasting |
| `fact_price_weekly` | item × store × fiscal week (priced weeks within the sales history) | `sell_price`, `price_index` (price ÷ the item-store median price; < 1 = discount), `pct_change` vs. previous priced week | 03 — price features |

## KPI and quality tables (`sql/04_kpis.sql`)

| table | grain | content |
|---|---|---|
| `kpi_item_store_profile` | item × store | `launch_date`, `first_sale_date`, `last_sale_date`, `active_days`, `total_units`, `total_revenue`, `mean_daily_units`, `zero_day_share`, `max_zero_run_days` (longest run of consecutive zero-sale days), `trailing_zero_days` (days from last sale to end of history; possible delisting) |
| `kpi_category_summary` | category | items, item-stores, units, revenue, revenue and unit share, zero-day share |
| `kpi_store_summary` | store | state, DC, items ranged, units, revenue, revenue share |
| `kpi_dc_weekly` | DC × fiscal week | units, revenue, items sold, `month_key` — base for the DC capacity / S&OP check |
| `kpi_category_weekly` | category × DC × fiscal week | units, revenue |
| `dq_checks` | check | `check_name`, `severity` (`error` fails the build, `info` is reported), `observed`, `expected` |

## Phase 2 tables (`scripts/02_stockout_detection.py`, `scripts/03_segmentation.py`)

| table | grain | content |
|---|---|---|
| `store_closed_days` | store × day | days with store total units < 5% of the store's median day (`units`, `share_of_median`) |
| `zero_runs` | one row per run of consecutive zero-sale open days, per item-store | `start_date`, `end_date`, `run_days`, `is_open_ended`, baseline (`baseline_side`, `baseline_days`, `baseline_zero_days`, `baseline_units`, `baseline_rate`), `p0`, `log10_p_run`, `flagged`, `run_class` (`stockout` / `out_of_assortment` / null) |
| `stg_day_status` | item × store × open day (warehouse only) | `units`, `status` (`open` / `stockout` / `out_of_assortment`), `units_adj` (imputed baseline rate on stockout days, 0 out of assortment) |
| `fact_demand_daily_dc_clean` | item × DC × day | `units` (observed), `units_adj` (observed + imputed), `active_store_days`, `stockout_store_days` — simulation input |
| `fact_demand_weekly_dc_clean` | item × DC × complete week — **cleaned planning grain** | `units`, `units_adj`, `active_store_days`, `stockout_store_days`, `censored_share`, `sell_price`, `revenue` — forecasting input |
| `kpi_item_store_censoring` | item × store | open, stockout and out-of-assortment days; observed and adjusted units |
| `segments` | item × DC (all 9,147) | `status` (`segmented` / `new` / `inactive`), `segment` (e.g. `AX`), `abc`, `xyz`, `sb_class`, demand stats (`mean_weekly`, `cv`, `adi`, `cv2`, `annual_value`, `value_cum_share`, `censored_weeks_share`), the same stats on raw sales (`raw_*`), and evaluation-year activity |

Results of each step: [`stockout_profile.md`](stockout_profile.md), [`segmentation_profile.md`](segmentation_profile.md) (auto-generated).

## Phase 3 tables (`scripts/04_forecast_backtest.py`)

| table | grain | content |
|---|---|---|
| `forecast_backtest` | item × DC × model × origin × horizon (calibration and evaluation years) | `grp` (selection segment), `year`, `model` (9 models + `selected`), `origin_week`, `target_week`, `h`, `forecast`, `actual` (stockout-adjusted), `observed` (sales), `censored_share` |
| `forecast_metrics` | year × model × segment (+ `All`) | `series`, `forecasts`, `wape`, `bias`, `mase`, `biased_share`, `actual_units` |
| `forecast_selection` | segment | `selected_model`, `best_model`, calibration WAPE / bias evidence |
| `forecast_selected` | item × DC × origin × horizon | forecasts of the method selected for the item's segment — input to Phase 4 safety stock and simulation |

Results: [`forecast_profile.md`](forecast_profile.md) (auto-generated).

## Phase 4 tables (`scripts/05_inventory_policy.py`, `scripts/06_simulation.py`)

| table | grain | content |
|---|---|---|
| `inventory_params` | item × DC | recommended (weekly) policy: `price`, `margin_pct`, `unit_cost`, `unit_margin`, lead time mean/sd, `weekly_demand`, `review_weeks`, `review_weeks_cost_rule`, `protection_days`, `sigma_week`, `r_protection`, `sigma_total`, `ss_<csl>` for every service option, `critical_ratio`, EOQ reference |
| `sim_results` | item × DC × policy × service option × year | `policy` (`current`, `current_clean`, `ss_ma8`, `proposed`, `proposed_costR`), `csl`, demand, filled, lost, average inventory units and value, orders, stockout days, cycles, annualised holding / ordering / lost-margin / total cost — **Phase 5 input** |
| `sim_policy_choice` | policy × ABC group | chosen CSL and calibration-year evidence |
| `sim_dc_weekly_receipts` | DC × week × policy × year | units received at each DC (current and recommended policy) — **Phase 6 input** |

## Phase 5 tables (`scripts/07_budget_optimization.py`)

| table | grain | content |
|---|---|---|
| `budget_frontier` | method × budget point | `method` (item-level optimum, segment-level optimum, uniform CSL), `budget`, calibration and evaluation inventory and fill, solver `status` |
| `budget_scenarios` | scenario × level | equal service, equal budget and 97% target: calibration and evaluation inventory / fill, change vs. today |
| `budget_allocation_segment` | scenario × segment | chosen cycle-service level and number of item-DCs |
| `budget_allocation_item` | scenario × item × DC | chosen cycle-service level (item-level model) — Excel model input |

## Phase 6 tables (`scripts/08_sop_capacity.py`)

| table | grain | content |
|---|---|---|
| `sop_weekly` | DC × week (plan year) | demand plan, actual demand, receipts under today's rule and the proposed policy, capacity, utilisation, excess units |
| `sop_monthly` | DC × month | demand plan, supply plan, capacity, utilisation, peak-week utilisation, weeks over, `flag` (OVER / TIGHT) |
| `sop_levers` | DC × week | LP solution: units handled at home, temporary capacity, pre-build stock, transfers in/out, lost units |
| `sop_lever_summary` | DC | weeks over capacity, excess units, lever units and costs |
| `sop_sensitivity` | case | lever plan totals under each capacity / cost assumption |

Synthetic per-item inputs are also saved on their own in `data/synthetic/item_params.parquet`.

## Synthetic layer

Synthetic inputs (item cost, lead times, holding/ordering/stockout costs, DC capacity, current
planner rule) are generated with a fixed seed into `data/synthetic/` in later phases. Every rule and
its sensitivity range is documented in [`assumptions.md`](assumptions.md).

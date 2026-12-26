# Methodology

This document grows phase by phase. Every figure quoted here comes from a script output; counts are
reproduced from the auto-generated [`data_profile.md`](data_profile.md).

## 1. Data source and provenance

**Source.** Demand, prices and calendar come from the **M5 Forecasting - Accuracy** competition
(Walmart unit sales, organized by the University of Nicosia's MOFC and hosted on Kaggle):
https://www.kaggle.com/c/m5-forecasting-accuracy/. In this project the retailer is presented under the
fictional name **Harbor & Main**; distribution centers, costs, lead times and capacity are synthetic
(see [`assumptions.md`](assumptions.md)).

**How the files were obtained.** Kaggle requires a signed-in account, so `scripts/00_download_data.py`
downloads the identical competition zip (`m5-forecasting-accuracy.zip`, 48,009,163 bytes) from a
public Zenodo mirror, https://zenodo.org/records/12636070 (CC-BY-4.0), and verifies it against the
MD5 published on that record (`86f57416a314197f40a17cc6fc60cbb4`). Three of the zip's five files are used:
`calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv`.

**Integrity checks against the organizers' documentation.** Because the mirror is a re-upload, the
loaded data was cross-checked with the official *M5 Competitors Guide* (Mcompetitions/M5-methods
repository on GitHub):

| fact | M5 Competitors Guide | this warehouse |
|---|---|---|
| products | 3,049 | 3,049 items |
| categories / departments | 3 / 7 | 3 / 7 |
| item-store series | 30,490 | 30,490 |
| days of sales history | 1,941 | 1,941 (2011-01-29 to 2016-05-22) |
| calendar range | 2011-01-29 to 2016-06-19 | 2011-01-29 to 2016-06-19 (1,969 days) |

All 18 automated data-quality checks pass (uniqueness of keys, contiguous calendar, no negative or
null sales, no non-positive prices, row-count reconciliation from daily to weekly to DC level).

## 2. Data foundation (Phase 1)

Built in DuckDB with SQL (`sql/01..04`), orchestrated by `scripts/01_build_warehouse.py`.

1. **Load** the three CSVs into typed raw tables after validating every header against a column contract.
2. **Reshape** the wide sales file (one column per day) to long format with `UNPIVOT`:
   59,181,090 item-store-day rows.
3. **Launch rule.** M5 lists all 3,049 items in all 10 stores from the first day, but an item is
   only ranged in a store from the first week it has a price record. 19,558 of the 30,490 item-store
   series start later than the first week, and 20.8% of all item-store-days fall before launch. The
   data confirms the rule: **zero units** were sold on any pre-launch day. Pre-launch days are excluded
   from every demand table; otherwise they would be read as zero demand and distort segmentation,
   forecast error and safety stock.
4. **Planning grain.** Weekly buckets follow the retailer fiscal week (Saturday–Friday). 277 complete
   weeks are kept; the final 2-day partial week (starting 2016-05-21) is dropped. The planning table is
   item × DC × week (`fact_demand_weekly_dc`); item × store × week and item × DC × day are kept for
   store splits and the day-by-day simulation.
5. **KPI tables** profile every item-store (launch, first/last sale, zero-day share, longest run of
   consecutive zero-sale days, days since last sale) as the input to stockout detection.

**What the data already shows.** After launch, 59.6% of item-store-days record zero sales (FOODS
51.1%, HOUSEHOLD 64.6%, HOBBIES 71.5%). Part of this is genuinely intermittent demand and part is
likely stockouts; M5 has no inventory data to separate the two. Phase 2 detects suspected stockouts
(censored demand) explicitly. FOODS is 58.0% of revenue, HOUSEHOLD 29.8% and HOBBIES 12.2%.

## 3. Store closures and stockout detection (Phase 2a)

Script: `scripts/02_stockout_detection.py` · results: [`stockout_profile.md`](stockout_profile.md) ·
parameters: `config.py` and [`assumptions.md`](assumptions.md) D5–D8.

Stockout detection runs before segmentation. (The original plan put segmentation first; the order was
swapped because censored zeros inflate variability and intermittency.) It works at item × store × day,
where stockouts actually happen.

1. **Store-closed days.** A store-day is closed when total store units fall below 5% of the store's
   median day. This finds every Christmas Day (all 10 stores, 0.1–0.3% of a normal day) and two one-off
   closures (WI_1 on 2011-02-02, TX_2 on 2015-03-24). The next-lowest store-day in the data is about 12%
   of normal, so the cut-off is a clean break. Closed days are removed from demand.
2. **Zero runs.** Consecutive zero-sale days per launched item-store (gaps-and-islands on a running day
   index that skips closed days): 6,584,569 runs.
3. **Test each run against the item-store's own normal behaviour.** p0 is the smoothed share of
   zero-sale days in the 56 open days before the run (or after it, when the run starts within 28 days of
   launch). A run of L zero days is flagged when p0^L < 10⁻⁴, i.e., ordinary demand would produce such a
   run less than once in 10,000 tries. A fast mover that rarely sells zero (p0 ≈ 0.01) is flagged after
   2–3 days; a slow mover with p0 = 0.9 needs about 90 days. Every run had a usable baseline.
4. **Classify.** Flagged runs up to 56 days are **stockouts**: those days' demand is imputed at the
   baseline daily rate. Longer flagged runs are **out-of-assortment** periods (typically 2–6 month gaps
   on items that normally sell about half a unit a day) and are excluded like pre-launch days.

**Results (full history):** 71,779 stockout runs covering 2.81% of open item-store-days, and 37,588
out-of-assortment runs covering 11.64%. Imputed lost demand is 4.24% of observed units (FOODS 4.64%,
HOUSEHOLD 3.48%, HOBBIES 3.06%). In the evaluation year, stockout days rise with velocity: 0.97% of days
for item-stores selling under 0.25 units/day, up to 4.51% for those selling 5+ per day. This matches the
"stockouts on fast movers" complaint, with a caveat: a short gap is only detectable on a fast mover, so
slow-mover rates are a lower bound.

**Sensitivity.** With alpha from 10⁻² to 10⁻⁵, estimated lost demand ranges from 7.38% to 3.58% of
units; with the stockout cut-off at 28 / 56 / 84 days it ranges from 2.82% to 5.64%. The lost-sales
figure is therefore an estimate with a range, not a measurement.

![Stockout example](images/stockout_example.png)
![Stockouts by velocity](images/stockout_by_velocity.png)

## 4. Demand segmentation (Phase 2b)

Script: `scripts/03_segmentation.py` · results: [`segmentation_profile.md`](segmentation_profile.md).

- **Grain and window.** Item × DC (9,147 combinations), using stockout-adjusted weekly demand over the
  52 complete weeks before the evaluation year (week starts 2014-05-24 to 2015-05-16). The evaluation
  year (2015-05-23 to 2016-05-14) is never used to segment, so later backtests and simulations are
  free of look-ahead.
- **Eligibility.** At least 26 active weeks: 8,732 item-DCs are segmented, 371 are `new` (1–25 weeks),
  44 are `inactive` (no active week in the window).
- **ABC** on annualised demand value (adjusted units × price), ranked network-wide, cut at 80% / 95%
  cumulative share. **XYZ** on the coefficient of variation of weekly demand (X < 0.5, Y < 1.0,
  Z ≥ 1.0). **Demand pattern** by Syntetos–Boylan: ADI (weeks per non-zero week) at 1.32 and CV² of
  non-zero weekly demand at 0.49.

**Findings**

- **Value is concentrated in stable items.** A items are 3,476 item-DCs (40%) carrying 80% of
  value. The single AX cell (34% of item-DCs) carries 70.1% of demand value, and X items overall carry
  82.6%. Z items are only 1.3% of value.
- **Intermittency is a store-level phenomenon.** At item × store × week, 19.0% of series are
  intermittent and 2.8% lumpy. At the item × DC × week planning grain, 91.1% are smooth and only 3.4%
  intermittent and 0.9% lumpy. Croston-type methods are therefore expected to matter for a small, mostly
  C-class tail (255 of the 296 intermittent item-DCs are C items). They become more relevant if
  store-level replenishment is planned.
- **Cleaning matters.** On raw sales instead of cleaned demand, 1,725 item-DCs (19.8%) would get a
  different XYZ class, almost all one class more volatile (1,342 Y→X, 296 Z→Y once cleaned), and 928
  (10.6%) a different demand pattern (721 "intermittent" become smooth). Without cleaning they would get
  extra safety stock against variability caused by stockouts, not by customers.
- **A items are censored most often.** Stockout days touch 11.9% of A item-DC weeks, against 10.2% for
  B and 6.0% for C.
- **Sensitivity.** Moving ABC cut-offs to 70/90 cuts A from 3,476 to 2,426 item-DCs. XYZ cut-offs of
  0.4/0.8 or 0.6/1.2 move the X count between 3,859 and 6,690. Phase 4 sets service levels by segment
  from costs, so the cut-offs determine grouping, not the targets themselves.

![ABC × XYZ](images/abc_xyz_matrix.png)
![Demand pattern by grain](images/demand_pattern_by_grain.png)

## 5. Forecast backtest and method selection (Phase 3)

Script: `scripts/04_forecast_backtest.py` (models in `scripts/forecast_models.py`) · results:
[`forecast_profile.md`](forecast_profile.md) · assumptions F1–F7.

**Design.** Weekly forecasts at the planning grain (item × DC, all 9,147 series, no sampling), on
stockout-adjusted demand. Rolling origins every 4 weeks, each forecasting the next 1–4 weeks, so every
week of a year is forecast exactly once. Every model is refit at every origin using only data up to
that origin. There are two years of origins:

- **Calibration year** (the segmentation year, 13 origins): the forecast method for each segment is
  chosen here, and the forecast errors that Phase 4 needs for safety stock are measured here.
- **Evaluation year** (final 52 weeks, 13 origins): the choice is scored out of sample. Neither method
  selection nor any parameter has seen these weeks.

**Models.**
- Baselines: naive (last week) and seasonal naive (same week last year).
- Current practice: an 8-week moving average.
- Exponential smoothing (statsmodels): simple, and with a damped additive trend.
- Intermittent-demand methods: Croston, SBA and TSB.
- **LightGBM global model:** one model across all series, retrained at each origin on the previous 104
  weeks of origins. It predicts demand scaled by the series' recent level, so one model can serve items
  of very different volumes. Features include lags, rolling means and volatility, the same week last
  year, planned price relative to recent and typical price, SNAP days, event counts by type, weeks to
  Christmas, week of year, and category, department and DC. It uses horizon as a feature (one model for
  all four horizons).

**Results (evaluation year, all series).**

| | WAPE | bias | MASE |
|---|---|---|---|
| Naive | 27.3% | −1.3% | 1.07 |
| 8-week moving average (current) | 25.1% | −1.3% | 0.93 |
| Simple exponential smoothing | 23.7% | −1.2% | 0.90 |
| ETS damped trend | 23.8% | −1.0% | 0.90 |
| Croston / SBA / TSB | 25.6% / 25.9% / 25.4% | −2.2% / −7.1% / −2.3% | 0.95 / 0.96 / 0.94 |
| Seasonal naive | 37.7% | −5.6% | 1.38 |
| **LightGBM** | **21.8%** | −2.4% | **0.85** |
| **Selected by segment** | **21.8%** | −2.3% | **0.85** |

- **Forecast value added.** The selected approach cuts WAPE by 3.3 points against the current moving
  average (25.1% → 21.8%, a 13% relative reduction) and by 5.5 points against naive. The gain holds at
  every horizon (h = 1: 23.6% → 20.2%; h = 4: 26.1% → 23.0%). It also holds on uncensored weeks scored
  against raw observed sales (24.9% → 21.8%), so it is not an artefact of the stockout imputation.
- **Method by segment** (calibration-year choice): LightGBM for AX, AY, AZ, BX, BY, BZ, CY and new
  items; the current moving average for CX (within one point of LightGBM, and simpler); simple
  exponential smoothing for CZ and for intermittent/lumpy item-DCs. Out of sample, the selection rule
  cost 1.3 WAPE points on CX, 2.3 on CZ and 0.9 on intermittent/lumpy against the best model in
  hindsight. On A items the gain is largest: AX 21.0% → 18.1%, AY 34.0% → 24.4%.
- **Honest negatives.**
  - Croston, SBA and TSB do **not** beat simple exponential smoothing even on the intermittent/lumpy
    segment (40.4–44.3% WAPE with −13.5% to −19.3% bias, against 33.1% and −4.4% for SES). At the
    DC × week grain these series are only mildly intermittent (Phase 2), and the methods' known
    downward bias dominates.
  - Seasonal naive is the worst model (41.5% of series persistently biased), because yearly seasonality
    is weak relative to week-to-week noise at this grain.
  - Damped trend adds nothing over simple smoothing.
- **Is LightGBM's advantage just future prices?** No. Refitting it with only the price known at the
  origin raises evaluation WAPE from 21.8% to 22.0%: 0.2 points of the 3.3-point gain.
- **Bias control.** Every recommended method has small overall bias (−1% to −2.5%). The share of
  persistently biased series (|annual bias| > 20%) is 2.9% for the selected approach, against 1.7% for
  the moving average. The moving average's lag smooths out bias, at the cost of accuracy.

![Forecast accuracy by segment](images/forecast_accuracy_by_segment.png)
![Forecast value added](images/forecast_value_added.png)

## 6. Inventory policy and simulation (Phase 4)

Scripts: `scripts/05_inventory_policy.py`, `scripts/06_simulation.py` (shared logic in `scripts/inventory.py`) ·
results: [`inventory_policy_profile.md`](inventory_policy_profile.md),
[`simulation_profile.md`](simulation_profile.md) · assumptions P1–P12.

**Synthetic layer (seeded).** Unit cost = price × (1 − category margin ± item noise); supplier→DC lead
times by category (Foods 5 ± 1.5 days, Household 10 ± 3, Hobbies 14 ± 4) plus a fixed 2-day DC→store
transfer; holding cost 25% a year; $2 per order line; the cost of a lost sale is its margin. These values
are assumptions, labelled as such in every output, with sensitivity ranges in `assumptions.md`.

**Stocking point.** Item × DC: the DC's stock serving its stores, replenished from suppliers. Demand is
the stockout-adjusted daily demand from Phase 2. Sales are lost when stock runs out.

**Current policy (baseline).** The same rule for every item: review weekly and order up to 4 weeks of
cover, based on the 8-week moving average of *sales*. Because lost sales are not recorded, a stockout
lowers the next order. The rule also ignores lead time and variability.

**Proposed policy: periodic review (R, S).**
- **Review:** weekly, the same cadence as today.
- **Order-up-to level:** the Phase 3 selected forecast over the protection period (review period +
  lead time), plus safety stock.
- **Safety stock:** z × √(σ²_forecast,P + (daily demand × σ_LT)²).
  - σ_forecast,P is the item's calibration-year weekly forecast-error RMSE, scaled to the protection
    period by the observed growth of cumulative error. The forecast error is used, not the standard
    deviation of demand.
  - That growth is faster than the square-root rule: for A items the 4-week cumulative error is 2.92×
    the 1-week error, against 2.0 if weekly errors were independent.
- **Service level per ABC group:** chosen from the cost trade-off. On the calibration year every
  service level from 80% to 99.8% is simulated, and each group gets the lowest one whose total cost
  (holding + ordering + lost margin) is within 0.5% of the minimum. The result is **99.5% for A and
  99% for B, C and new items**. This matches the analytic critical ratio (lost margin against holding a
  unit for one week ≈ 0.99): because a lost sale costs about 30–40% of price while a week of holding
  costs about 0.5% of unit cost, high service is economic for every class. Differentiation therefore
  comes mainly from the budget constraint (Phase 5), not from the cost optimum.

**Simulation.**
- Day-by-day replay of the evaluation year for all 9,147 item-DCs, with parameters frozen from the
  calibration year.
- Random supplier lead times, with the same random draws for every policy so the comparison is fair.
- A 28-day warm-up is excluded; costs are annualised.
- The vectorised simulator replays all item-DCs and policy variants for a year in about 1 second, so
  every option and sensitivity case is fully simulated rather than approximated.

**Results (evaluation year).**

| | fill rate | stockout days | avg inventory | days of supply | total cost |
|---|---|---|---|---|---|
| Current rule | 95.3% | 6.7% | $1,213,679 | 15.5 | $2,123,655 |
| Proposed (99–99.5% CSL) | **98.8%** | 1.1% | $1,229,750 | 15.0 | **$1,363,959 (−35.8%)** |
| Proposed at today's 95.3% fill | 95.3% | – | **$733,417 (−40%)** | – | – |
| Proposed at the 97% target | 97.0% | – | $877,664 (−28%) | – | – |

- **Working capital.**
  - At equal service, the proposed policy releases about **$480K (40%)** of inventory.
  - At equal inventory, it raises fill from 95.3% to 98.8%, above the 97% target.
  - The equal-service and target figures interpolate the uniform-service-level curve. Phase 5 optimises
    the allocation instead.
- **Where the gain comes from** (same service levels):
  1. Current rule (sales-based): 95.3% fill on $1,213,679.
  2. The same rule on cleaned demand: **97.9% fill** on $1,309,050. Removing the censored-sales trap is
     the single largest service gain.
  3. Forecast-error safety stock with the moving-average forecast: 98.9% fill on $1,360,940.
  4. The same with the selected forecast: 98.8% fill on $1,229,750. The better forecast saves $131K at
     the same service levels, or $85K measured at a common 98% fill.
- **The paradox, explained.** The uniform 4-weeks-of-cover rule over-stocks short-lead-time, stable items
  and under-stocks long-lead-time, variable ones:
  - Foods holds 18.0 days of supply at 96.7% fill. The proposed policy needs 13.0 days for 98.8%.
  - Hobbies holds only 9.0 days, at 86.8% fill with stockouts on 19.1% of days. The proposed policy uses
    20.0 days for 99.1%.

  By ABC group, A-item inventory falls ($930,882 → $873,814) while fill rises 96.7% → 99.1%. C items
  get more stock ($54,389 → $86,730) and their fill rises 87.0% → 97.8%. The data does not support the
  brief's "excess on slow movers": in the simulation the excess sits in short-lead-time, high-volume
  items.
- **Option: a cost-based review period.**
  - What changes: reviewing B/C items every 4 weeks and most A items every 2 or 4 weeks cuts order lines
    from 400,488 to 130,461 and total cost to $969,125.
  - The cost: average inventory rises to $1,852,806 (+53% vs. today).
  - Recommendation: keep weekly review because working capital is the VP's priority. Revisit if
    order-line handling costs are confirmed to be material.
- **Sensitivity** (one assumption changed, service levels held at the base choice):
  - Holding cost 15–35% or order cost $1–$5: proposed total cost stays 20–46% below today's.
  - Lead times 1.5× longer: the current rule falls to 88.3% fill. The proposed policy holds 98.7%, using
    +60% inventory.
  - Current rule at 5 weeks of cover: it reaches 97.6% fill on $1,827,889. The proposed policy beats
    that with 33% less inventory.

![Current vs proposed](images/simulation_current_vs_proposed.png)
![Service vs inventory](images/service_vs_inventory_curve.png)

## 7. Inventory budget allocation and efficient frontier (Phase 5)

Script: `scripts/07_budget_optimization.py` · results: [`optimization_profile.md`](optimization_profile.md).

**Model.** A multiple-choice knapsack, solved with PuLP and the HiGHS MIP solver (PuLP 2.x API; the
CBC binary bundled with PuLP does not run natively on Apple Silicon).

- One binary per item-DC × cycle-service option: x[i,k] = 1 if item-DC i gets option k, with
  Σ_k x[i,k] = 1. Options are the 8 levels from 80% to 99.8%.
- The data are exact: each option's average inventory and units filled come from the Phase 4
  day-by-day simulation of the proposed policy.
- **Max-service form:** maximise Σ filled[i,k]·x[i,k] subject to Σ inventory[i,k]·x[i,k] ≤ budget.
- **Min-inventory form:** minimise inventory subject to units filled ≥ target fill × demand.
- **Two granularities:**
  - **Item level:** 9,103 item-DCs × 8 options = 72,824 binaries, solved in about 2 seconds.
  - **Segment level:** one service level for each of 11 segments, which a planner can run as a table.
- **Fixed items:** the 44 item-DCs with no calibration-year demand keep the new-item level (99%) so the
  optimiser cannot starve them.
- **No look-ahead:** allocations are chosen on the calibration year and scored on the evaluation year.
- The frontier sweeps 14 budgets at each granularity. Every solve returned Optimal (gap tolerance 10⁻⁴).

**Results (evaluation year, read on the out-of-sample frontier).**

| allocation | inventory at today's 95.3% fill | released | inventory for 97% fill | fill on today's $1.21M |
|---|---|---|---|---|
| Item-level optimum | $693,835 | **$519,844 (42.8%)** | $813,525 (−33.0%) | 98.7% |
| Segment-level optimum | $726,230 | $487,449 (40.2%) | $864,144 (−28.8%) | 98.8% |
| Same service level for every item | $733,417 | $480,262 (39.6%) | $877,664 (−27.7%) | 98.8% |

- **Answer to the working-capital question.** Today's service needs about **$0.52M (43%) less
  inventory** with an item-level allocation. Alternatively, today's inventory supports **98.7% fill**,
  above the 97% target.
- **Where optimisation adds value.** The item-level optimum beats a uniform service level by up to
  0.75 fill points where the budget is tight ($0.71–0.77M), and saves $64K (7%) at the 97% target and
  $40K at today's service. The advantage shrinks as the budget grows. At today's budget it is 0.1 points
  *below* uniform out of sample, and all allocations land at 98.7–98.8%: when money is not tight, the
  simple cost-chosen policy of Phase 4 is already on the frontier.
- **Segment-level service levels barely beat a uniform level** (40.2% vs 39.6% released). Most of the
  gain comes from item-specific differences inside each segment, such as lead time, error growth and
  unit cost, which an item-level model captures and a segment table does not.
- **Overfitting check.**
  - Allocations targeted at 97% on the calibration year deliver **96.2%** (item) and **96.6%** (segment)
    out of sample. The item model trades a little robustness for efficiency.
  - In practice: re-optimise each planning cycle and set the target about 0.5–1 point above the
    service level that must actually be achieved.
- **Cycle service level is not fill rate.** When budget is tight, the optimiser puts stable AX items at
  the lowest cycle service level (80%) and C items higher (CX 95%). A stable, high-volume item already
  fills about 94% of units at an 80% cycle service level, so extra safety stock buys few units per
  dollar there. At today's budget the picture reverses to high service everywhere: A median 99.5%,
  B and C 99%, with 71% of A item-DCs at 99% or more.

![Efficient frontier](images/efficient_frontier.png)

## 8. S&OP capacity check (Phase 6)

Script: `scripts/08_sop_capacity.py` · results: [`sop_profile.md`](sop_profile.md) · one-page output:
[`sop_decision_summary.md`](sop_decision_summary.md) · assumptions C1–C7.

**The view.** The evaluation year is treated as the plan year. For each DC and week:
- **Demand plan:** the selected forecast, summed over items.
- **Supply plan:** the units the proposed inventory policy receives at the DC in the Phase 4 simulation.
- **Capacity:** a synthetic weekly inbound handling capacity, set at 120% of the DC's average weekly
  inbound in the previous year, i.e. capacity sized on last year's volume.

Months are flagged `OVER` when inbound reaches capacity and `TIGHT` when it reaches 95% of capacity
or any week is over. The first 4 simulation weeks are excluded as start-up.

**Lever optimisation.** A linear program (PuLP + HiGHS) over 48 weeks × 3 DCs chooses the least-cost
mix of four levers:
- **Pre-build:** receive early and hold the stock (25% a year holding), with stored pre-build capped at
  one week of the DC's average inbound.
- **Temporary capacity:** labour or overtime at $0.12 per unit, up to +10% of capacity.
- **Transfer:** handle the volume at another DC and truck it, at $0.30 per unit.
- **Lost sales,** charged at unit margin.

Flow balance makes sure every planned receipt is either received by its week or counted as lost.

**Results.**

| DC | capacity / week | avg inbound (plan) | utilisation | weeks over | least-cost levers |
|---|---|---|---|---|---|
| West (CA) | 129,342 | 124,618 | 96% | 19 | pre-build (peak stock 15,224) + 6,358 units temporary capacity |
| South (TX) | 85,461 | 78,014 | 91% | 3 | pre-build (6,090) + 1,107 units temporary capacity |
| Midwest (WI) | 86,724 | 85,573 | 99% | 17 | pre-build (44,809) + 82,991 units temporary capacity |

- **39 DC-weeks over capacity.** The least-cost plan is $16,264 a year, with no transfers and no lost
  sales. Pre-build always comes first: one week of holding costs about half a cent per unit, against
  12 cents for temporary capacity.
- **The Midwest DC is structurally short, not peak-short.** From January its inbound sits above
  capacity almost every week, because volume grew about 15% year on year. That calls for a capacity
  decision, not a peak plan.
- **Better service costs throughput.** The proposed policy receives 3.5% more units than today's rule,
  because it loses fewer sales. That adds 13 DC-weeks over capacity, and lever cost rises from $8,170
  to $16,264. This is small against the policy's inventory-cost savings, but it should be planned for.
- **Sensitivity.**
  - At 110% capacity sizing: 98 DC-weeks over and $106,825 of lever cost. Transfers (33,530 units)
    become necessary, and 1,732 units are lost.
  - At 130% sizing: 9 weeks over and $2,099.
  - Without pre-build, temporary capacity more than doubles and the cost rises to $35,065.
  - Doubling the transfer cost changes nothing, because no transfers are used.

The one-page [S&OP decision summary](sop_decision_summary.md) pulls together the decisions from every
phase: forecasting method, replenishment policy and service targets, the working-capital point on the
frontier, the peak lever plan, and a structural capacity review for the Midwest DC.

![DC capacity vs plan](images/dc_capacity_vs_plan.png)

## 9. Business outputs (Phase 7)

**Excel model** (`scripts/09_build_excel.py` → `excel/inventory_policy_model.xlsx`). It contains 574 live
formulas and uses only Excel-2007-era functions, so it calculates in any version. Recalculated with
LibreOffice: 0 errors.

- **Inputs:** every assumption in its own cell, in blue; key synthetic assumptions in yellow.
- **SS_ROP_Calculator:** safety stock, order-up-to level, reorder point, EOQ, analytic fill rate and
  the critical ratio for one item. Pre-filled with a real AX item, its safety stock reconciles exactly
  to the pipeline.
- **SKU_Data:** 40 representative item-DCs, stratified by segment with a fixed seed. The combined σ is
  rebuilt by formula and matches the pipeline for every SKU.
- **Scenarios:** five service-target and cost scenarios using the analytic normal-loss model.
  - Its fill rates are more optimistic than the simulation's, because it ignores lost-sales dynamics,
    so the simulation stays authoritative.
  - The direction of every comparison matches the simulation. "Lean service" holds 31% less inventory
    but costs 17% more in total.
- **Solver_Allocation:** the same multiple-choice knapsack as Phase 5 on the 40 SKUs × 5 service
  options, i.e. 200 binaries, Excel Solver's limit. The Solver model is pre-loaded. The sheet opens at
  the PuLP optimum and reproduces its objective to within 0.0001 units.
- **Frontier:** the evaluation-year frontier with a native Excel chart.

One verification finding: Excel evaluates `-x^2` as `(-x)^2`. The normal loss function must therefore
be written `EXP(-(z^2)/2)`. A first build had this wrong; it was caught by checking L(z) against scipy,
and is now asserted.

**Executive memo** (`scripts/10_figures_and_memo.py` → `docs/executive_memo.md` / `.pdf`). Two pages
for the VP of Supply Chain: bottom line, a today-vs.-proposed scorecard, four findings, four decisions,
the efficient frontier and caveats. Every number is read from the warehouse tables, so a rerun
regenerates a consistent memo.

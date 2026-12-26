# Assumptions

Every synthetic or judgment-based input used by the analysis is listed here with its value,
rationale and the sensitivity range tested. Values live in `scripts/config.py`; generated
tables are written (fixed seed) to `data/synthetic/`.

## Data handling (Phase 1, real data)

| # | assumption | rule | rationale |
|---|---|---|---|
| D1 | Launch date | An item-store's demand history starts at its first priced fiscal week. Earlier days are excluded. | M5 lists every item in every store from day 1; zeros before the first price record mean "not ranged", not "no demand". |
| D2 | Planning bucket | Fiscal week (Sat–Fri); partial weeks at the edge of the history are dropped from weekly tables. | Weekly is the planning grain for replenishment; partial weeks would understate demand. |
| D3 | DC assignment | Each store is served by the single fictional DC in its state (`DC_CA`, `DC_TX`, `DC_WI`). | Network is fictional; one DC per state keeps lead times and capacity interpretable. |
| D4 | Weekly DC price | Unit-weighted average of store prices (simple average in zero-sale weeks). | Represents the price at which the DC's volume actually sold. |
| D5 | Store-closed day | Store total units < 5% of the store's median day → closed; removed from demand. | Finds every Christmas plus two one-off closures; the next-lowest day is ~12% of normal, so any cut-off from 4% to 11% gives the same days. |
| D6 | Stockout test | Zero run of L days flagged when p0^L < alpha, alpha = 10⁻⁴; p0 = (zero days + 0.5) / (days + 1) over the 56 open days before the run (after it if < 28 days before). | Uses each item-store's own zero frequency, so it adapts to slow and fast movers. Sensitivity (alpha 10⁻² to 10⁻⁵): stockout days 7.82% to 2.10% of open days. |
| D7 | Stockout vs. out of assortment | Flagged runs ≤ 56 days = stockout (demand imputed at the baseline daily rate); longer = out of assortment (excluded). | Two months is a long but plausible replenishment failure; longer gaps behave like ranging decisions. Sensitivity (28 / 84 days): imputed demand 2.82% / 5.64% of units (4.24% used). |
| D8 | Imputation rate | Imputed demand per stockout day = baseline mean daily units (same window as D6). | Simple and auditable; ignores seasonality inside the run. |
| D9 | Time windows | Evaluation year = final 52 complete weeks (2015-05-23 to 2016-05-14 week starts); segmentation = the 52 weeks before. | Segments and parameters use only data available before the evaluation year. |
| S1 | ABC | Annualised demand value (adjusted units × price), network-wide, cut at 80% / 95% cumulative share. | Standard Pareto cut-offs. Sensitivity: 70/90 → 2,426 A; 80/95 → 3,476 A. |
| S2 | XYZ | CV of weekly demand: X < 0.5, Y < 1.0, Z ≥ 1.0. | Common practitioner cut-offs. Sensitivity: 0.4/0.8 → 3,859 X; 0.6/1.2 → 6,690 X. |
| S3 | Demand pattern | Syntetos–Boylan: ADI 1.32 weeks, CV² 0.49. | Published cut-offs (Syntetos, Boylan & Croston 2005). |
| S4 | Minimum history | ≥ 26 active weeks in the segmentation window; else `new`. | Half a year is the minimum for a stable CV estimate. |
| F1 | Forecast design | Weekly item × DC forecasts made every 4 weeks for the next 1–4 weeks; every model refit at every origin. | Four weeks covers the supplier lead time plus review period that Phase 4 needs; non-overlapping 4-week blocks forecast every week exactly once per year. |
| F2 | Current planner method | 8-week moving average of weekly demand. | A typical spreadsheet rule; it is the "current" baseline for FVA and the Phase 4 current policy. |
| F3 | Planned price known 4 weeks ahead | LightGBM uses the target week's shelf price (promotion calendar). | Retail promotions are planned weeks ahead. Tested by ablation (price at origin only); see `forecast_profile.md`. |
| F4 | Intermittent-demand smoothing | Croston / SBA alpha = 0.1; TSB alpha = beta = 0.1 (not optimised). | Common literature defaults; optimised constants tend to overfit short, sparse series. |
| F5 | Method selection | Chosen per segment on the calibration year: simplest model within 1 WAPE point of the best, with absolute bias ≤ 5%. | Prefers simple, explainable methods unless a complex one clearly adds value. |
| F6 | No 52-week Holt-Winters | Seasonal ETS with a 52-week season is not fitted. | About 4 years of weekly data gives too few seasonal cycles for stable estimates; yearly seasonality is covered by seasonal naive (as a test) and by LightGBM (Christmas distance, week of year, same week last year). |
| F7 | Persistently biased series | A series whose forecast bias over a year exceeds ±20% of its demand. | A cumulative tracking signal over 52 weekly errors breaches ±4 even for unbiased forecasts, so it is not informative at this length. |

## Synthetic layer — inventory (Phase 4). SYNTHETIC: affects every cost, inventory and service figure.

| # | assumption | value | rationale | sensitivity tested |
|---|---|---|---|---|
| P1 | Gross margin by category | FOODS 30%, HOUSEHOLD 38%, HOBBIES 42%, plus item noise ±5 pp (seeded) | Typical US general-merchandise margins | not varied (scales both policies equally) |
| P2 | Unit cost | price × (1 − margin); price = item-DC average before the evaluation year | Cost derived from the real shelf price | – |
| P3 | Supplier → DC lead time | Normal per order: FOODS 5 ± 1.5 days, HOUSEHOLD 10 ± 3, HOBBIES 14 ± 4; minimum 2 days | Perishable grocery replenishes fastest; imported hobby goods slowest | all lead times × 1.5 |
| P4 | DC → store transfer | fixed 2 days, added to every lead time | Daily store deliveries from a regional DC | – |
| P5 | Holding cost | 25% of unit cost per year | Capital, storage, shrink | 15% / 35% |
| P6 | Order cost | $2 per order line | Marginal cost of an automated PO line plus receiving | $1 / $5 |
| P7 | Lost-sale cost | unit margin (no goodwill penalty) | Conservative: understates the cost of stockouts | – |
| P8 | Current planner rule | weekly review; order up to 4 weeks × 8-week moving average of sales, every item | A common spreadsheet rule; uses censored sales | 3 / 5 weeks of cover |
| P9 | Service target | 97% fill rate | VP's stated target (business assumption) | – |
| P10 | Simulation | lost sales; random lead times (same draws for every policy); 28-day warm-up; inventory = average on-hand at cost | Fair, reproducible comparison | – |
| P11 | Service-level choice | per ABC group, the lowest CSL within 0.5% of minimum calibration-year total cost | Avoid buying inventory for negligible savings | grid 80%–99.8% |
| P12 | Review period | weekly (recommended); option: 1 / 2 / 4 weeks minimising ordering + cycle + safety-stock holding cost | Weekly keeps today's cadence and minimises inventory | simulated both |

## Synthetic layer — DC capacity and S&OP levers (Phase 6). SYNTHETIC: affects only the capacity view.

| # | assumption | value | rationale | sensitivity tested |
|---|---|---|---|---|
| C1 | DC inbound capacity | 120% of each DC's calibration-year average weekly receipts under today's rule | Capacity sized on last year's volume with normal headroom; binds at peaks and under growth | 110% / 130% |
| C2 | Capacity unit | item units received per week (no case or pallet conversion) | M5 has no pack data | – |
| C3 | Pre-build | receive ahead of need; stored pre-build ≤ 1 week of the DC's average receipts; holding at P5 | Storage space and shelf life limit pulling volume forward | none allowed |
| C4 | Temporary capacity | +10% of weekly capacity at most, $0.12 premium per unit | Overtime / agency labour premium on inbound handling | $0.24 |
| C5 | Inter-DC transfer | $0.30 per unit handled at another DC and trucked to the home DC's stores | Long-haul between regional DCs plus double handling | $0.60 |
| C6 | Unmet receipts | lost sales at the DC's average unit margin | Consistent with P7 | – |
| C7 | Plan year and start-up | evaluation year; first 4 simulation weeks excluded | Removes the simulation start-up dip in receipts | – |

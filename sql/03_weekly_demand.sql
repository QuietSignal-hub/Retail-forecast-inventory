-- =============================================================================
-- 03_weekly_demand.sql — analysis-ready demand tables at the planning grains.
--
-- Rules applied to every table here:
--   * only launched item-store days count as observed demand;
--   * weekly tables keep complete 7-day fiscal weeks only (dim_week.is_complete).
-- Suspected stockouts (censored zeros) are NOT removed here; they are detected in
-- scripts/03_stockout_detection.py so the raw signal stays auditable.
-- =============================================================================

-- ---------------------------------------------------------------- daily item x DC
-- Used by the day-by-day inventory simulation at DC level.
CREATE OR REPLACE TABLE fact_demand_daily_dc AS
SELECT
    item_id,
    dc_id,
    date,
    wm_yr_wk,
    CAST(sum(units) AS BIGINT)                   AS units,
    sum(revenue)                 AS revenue,
    count(*)                     AS n_stores_active
FROM fact_sales_daily
WHERE is_launched
GROUP BY item_id, dc_id, date, wm_yr_wk
ORDER BY item_id, dc_id, date;

-- ---------------------------------------------------------------- weekly item x store
CREATE OR REPLACE TABLE fact_demand_weekly_store AS
SELECT
    f.item_id,
    f.store_id,
    f.dc_id,
    f.wm_yr_wk,
    w.week_start,
    CAST(sum(f.units) AS BIGINT)                            AS units,
    sum(f.revenue)                          AS revenue,
    avg(f.sell_price)                       AS sell_price,
    CAST(sum((f.units = 0)::INTEGER) AS INTEGER)             AS zero_days,
    CAST(sum(f.price_missing::INTEGER) AS INTEGER)           AS price_missing_days
FROM fact_sales_daily f
JOIN dim_week w USING (wm_yr_wk)
WHERE f.is_launched AND w.is_complete
GROUP BY f.item_id, f.store_id, f.dc_id, f.wm_yr_wk, w.week_start
ORDER BY f.item_id, f.store_id, f.wm_yr_wk;

-- ---------------------------------------------------------------- weekly item x DC (planning grain)
-- sell_price = unit-weighted average across the DC's active stores
-- (falls back to the simple average in weeks with zero units).
CREATE OR REPLACE TABLE fact_demand_weekly_dc AS
SELECT
    item_id,
    dc_id,
    wm_yr_wk,
    week_start,
    CAST(sum(units) AS BIGINT)                                                   AS units,
    sum(revenue)                                                 AS revenue,
    coalesce(sum(revenue) / nullif(sum(units), 0), avg(sell_price)) AS sell_price,
    count(*)                                                     AS n_stores_active
FROM fact_demand_weekly_store
GROUP BY item_id, dc_id, wm_yr_wk, week_start
ORDER BY item_id, dc_id, wm_yr_wk;

-- ---------------------------------------------------------------- weekly price history (item x store)
-- price_index = price / the item-store's median price (1.0 = regular price);
-- pct_change vs. the previous priced week. Feeds the forecasting price features.
CREATE OR REPLACE TABLE fact_price_weekly AS
WITH p AS (
    SELECT
        sp.item_id, sp.store_id, s.dc_id, sp.wm_yr_wk, w.week_start, sp.sell_price,
        median(sp.sell_price) OVER (PARTITION BY sp.item_id, sp.store_id) AS median_price,
        lag(sp.sell_price)    OVER (PARTITION BY sp.item_id, sp.store_id ORDER BY sp.wm_yr_wk) AS prev_price
    FROM raw_sell_prices sp
    JOIN dim_store s USING (store_id)
    JOIN dim_week  w USING (wm_yr_wk)
)
SELECT
    item_id, store_id, dc_id, wm_yr_wk, week_start, sell_price,
    sell_price / median_price                          AS price_index,
    (sell_price - prev_price) / prev_price             AS pct_change
FROM p
ORDER BY item_id, store_id, wm_yr_wk;

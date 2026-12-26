-- =============================================================================
-- 04_kpis.sql — descriptive KPI tables and data-quality checks.
-- All counts quoted in docs come from these tables (via docs/data_profile.md).
-- =============================================================================

-- ---------------------------------------------------------------- item-store demand profile
-- Launched days only. max_zero_run_days and trailing_zero_days are the raw inputs
-- for suspected-stockout / delisting detection in scripts/03_stockout_detection.py.
CREATE OR REPLACE TABLE kpi_item_store_profile AS
WITH f AS (
    SELECT * FROM fact_sales_daily WHERE is_launched
),
zero_runs AS (           -- gaps-and-islands: consecutive zero-sale days share one key
    SELECT item_id, store_id, count(*) AS run_len
    FROM (
        SELECT item_id, store_id,
               date - CAST(row_number() OVER (PARTITION BY item_id, store_id ORDER BY date) AS INTEGER) AS run_key
        FROM f
        WHERE units = 0
    )
    GROUP BY item_id, store_id, run_key
),
max_run AS (
    SELECT item_id, store_id, max(run_len) AS max_zero_run_days
    FROM zero_runs GROUP BY item_id, store_id
),
last_day AS (
    SELECT max(date) AS last_history_date FROM dim_calendar WHERE in_sales_history
)
SELECT
    f.item_id,
    i.dept_id,
    i.cat_id,
    f.store_id,
    any_value(f.dc_id)                               AS dc_id,
    min(f.date)                                      AS launch_date,
    min(f.date) FILTER (WHERE f.units > 0)           AS first_sale_date,
    max(f.date) FILTER (WHERE f.units > 0)           AS last_sale_date,
    count(*)                                         AS active_days,
    CAST(sum(f.units) AS BIGINT)                                     AS total_units,
    sum(f.revenue)                                   AS total_revenue,
    avg(f.units)                                     AS mean_daily_units,
    avg((f.units = 0)::INTEGER)                      AS zero_day_share,
    coalesce(any_value(m.max_zero_run_days), 0)      AS max_zero_run_days,
    datediff('day',
             coalesce(max(f.date) FILTER (WHERE f.units > 0), min(f.date) - 1),
             any_value(ld.last_history_date))        AS trailing_zero_days
FROM f
JOIN dim_item i USING (item_id)
CROSS JOIN last_day ld
LEFT JOIN max_run m ON m.item_id = f.item_id AND m.store_id = f.store_id
GROUP BY f.item_id, i.dept_id, i.cat_id, f.store_id
ORDER BY f.item_id, f.store_id;

-- ---------------------------------------------------------------- category summary
CREATE OR REPLACE TABLE kpi_category_summary AS
SELECT
    cat_id,
    count(DISTINCT item_id)                              AS n_items,
    count(*)                                             AS n_item_stores,
    CAST(sum(total_units) AS BIGINT)                                     AS units,
    sum(total_revenue)                                   AS revenue,
    sum(total_revenue) / sum(sum(total_revenue)) OVER () AS revenue_share,
    sum(total_units * 1.0) / sum(sum(total_units)) OVER () AS unit_share,
    sum(zero_day_share * active_days) / sum(active_days) AS zero_day_share
FROM kpi_item_store_profile
GROUP BY cat_id
ORDER BY revenue DESC;

-- ---------------------------------------------------------------- store / DC summary
CREATE OR REPLACE TABLE kpi_store_summary AS
SELECT
    p.store_id,
    s.state_id,
    p.dc_id,
    count(*)                                             AS n_items_ranged,
    CAST(sum(p.total_units) AS BIGINT)                                   AS units,
    sum(p.total_revenue)                                 AS revenue,
    sum(p.total_revenue) / sum(sum(p.total_revenue)) OVER () AS revenue_share
FROM kpi_item_store_profile p
JOIN dim_store s USING (store_id)
GROUP BY p.store_id, s.state_id, p.dc_id
ORDER BY p.store_id;

-- ---------------------------------------------------------------- weekly DC throughput (S&OP base)
CREATE OR REPLACE TABLE kpi_dc_weekly AS
SELECT
    d.dc_id,
    d.wm_yr_wk,
    d.week_start,
    w.month_key,
    CAST(sum(d.units) AS BIGINT)    AS units,
    sum(d.revenue)  AS revenue,
    count(DISTINCT d.item_id) FILTER (WHERE d.units > 0) AS n_items_sold
FROM fact_demand_weekly_dc d
JOIN dim_week w USING (wm_yr_wk)
GROUP BY d.dc_id, d.wm_yr_wk, d.week_start, w.month_key
ORDER BY d.dc_id, d.wm_yr_wk;

-- ---------------------------------------------------------------- weekly category x DC
CREATE OR REPLACE TABLE kpi_category_weekly AS
SELECT
    i.cat_id,
    d.dc_id,
    d.wm_yr_wk,
    d.week_start,
    CAST(sum(d.units) AS BIGINT)   AS units,
    sum(d.revenue) AS revenue
FROM fact_demand_weekly_dc d
JOIN dim_item i USING (item_id)
GROUP BY i.cat_id, d.dc_id, d.wm_yr_wk, d.week_start
ORDER BY i.cat_id, d.dc_id, d.wm_yr_wk;

-- ---------------------------------------------------------------- data-quality checks
-- severity: 'error' fails the build; 'info' is reported in docs/data_profile.md.
CREATE OR REPLACE TABLE dq_checks AS
WITH n_day_cols AS (
    SELECT count(*) AS n FROM (DESCRIBE raw_sales_wide) WHERE regexp_matches(column_name, '^d_[0-9]+$')
)
SELECT 'calendar dates are contiguous' AS check_name, 'error' AS severity,
       (SELECT datediff('day', min(date), max(date)) + 1 FROM raw_calendar)::DOUBLE AS observed,
       (SELECT count(*) FROM raw_calendar)::DOUBLE AS expected
UNION ALL
SELECT 'calendar d is unique', 'error',
       (SELECT count(DISTINCT d) FROM raw_calendar), (SELECT count(*) FROM raw_calendar)
UNION ALL
SELECT 'sales id is unique', 'error',
       (SELECT count(DISTINCT id) FROM raw_sales_wide), (SELECT count(*) FROM raw_sales_wide)
UNION ALL
SELECT 'sales item x store is unique', 'error',
       (SELECT count(*) FROM (SELECT DISTINCT item_id, store_id FROM raw_sales_wide)),
       (SELECT count(*) FROM raw_sales_wide)
UNION ALL
SELECT 'sales grid = items x stores (every item listed in every store)', 'info',
       (SELECT count(*) FROM raw_sales_wide),
       (SELECT count(*) FROM dim_item) * (SELECT count(*) FROM dim_store)
UNION ALL
SELECT 'stores', 'error', (SELECT count(*) FROM dim_store), 10
UNION ALL
SELECT 'states', 'error', (SELECT count(DISTINCT state_id) FROM dim_store), 3
UNION ALL
SELECT 'every sales day maps to a calendar date', 'error',
       (SELECT count(*) FROM dim_calendar WHERE in_sales_history), (SELECT n FROM n_day_cols)
UNION ALL
SELECT 'daily fact rows = series x days', 'error',
       (SELECT count(*) FROM fact_sales_daily),
       (SELECT count(*) FROM raw_sales_wide) * (SELECT n FROM n_day_cols)
UNION ALL
SELECT 'no negative unit sales', 'error',
       (SELECT count(*) FROM fact_sales_daily WHERE units < 0), 0
UNION ALL
SELECT 'no null unit sales', 'error',
       (SELECT count(*) FROM fact_sales_daily WHERE units IS NULL), 0
UNION ALL
SELECT 'price key (store, item, week) is unique', 'error',
       (SELECT count(*) FROM (SELECT DISTINCT store_id, item_id, wm_yr_wk FROM raw_sell_prices)),
       (SELECT count(*) FROM raw_sell_prices)
UNION ALL
SELECT 'no non-positive prices', 'error',
       (SELECT count(*) FROM raw_sell_prices WHERE sell_price <= 0), 0
UNION ALL
SELECT 'every item-store has a price record (launch)', 'info',
       (SELECT count(*) FROM item_store_launch), (SELECT count(*) FROM raw_sales_wide)
UNION ALL
SELECT 'units sold before launch (should be 0)', 'info',
       (SELECT coalesce(sum(units), 0) FROM fact_sales_daily WHERE NOT is_launched), 0
UNION ALL
SELECT 'launched days with no price record', 'info',
       (SELECT count(*) FROM fact_sales_daily WHERE is_launched AND price_missing), 0
UNION ALL
SELECT 'weekly store demand = launched daily units (complete weeks)', 'error',
       (SELECT sum(units) FROM fact_demand_weekly_store),
       (SELECT sum(f.units) FROM fact_sales_daily f JOIN dim_week w USING (wm_yr_wk)
         WHERE f.is_launched AND w.is_complete)
UNION ALL
SELECT 'weekly DC demand = weekly store demand', 'error',
       (SELECT sum(units) FROM fact_demand_weekly_dc), (SELECT sum(units) FROM fact_demand_weekly_store);

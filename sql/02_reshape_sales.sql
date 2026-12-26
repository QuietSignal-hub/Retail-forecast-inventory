-- =============================================================================
-- 02_reshape_sales.sql — dimensions and the daily item-store fact (wide -> long).
--
-- Key data decision: an item-store is "launched" from the first fiscal week that
-- has a price record. Days before launch are structural zeros (item not ranged
-- in the store), not demand, and are flagged so every downstream table excludes them.
-- =============================================================================

-- ---------------------------------------------------------------- dim_calendar
-- d_num: day index; in_sales_history = the day has observed sales in the sales file.
CREATE OR REPLACE TABLE dim_calendar AS
WITH hist AS (
    SELECT max(CAST(substr(column_name, 3) AS INTEGER)) AS last_d
    FROM (DESCRIBE raw_sales_wide)
    WHERE regexp_matches(column_name, '^d_[0-9]+$')
)
SELECT
    c.date,
    c.d,
    CAST(substr(c.d, 3) AS INTEGER)                         AS d_num,
    c.wm_yr_wk,
    min(c.date) OVER (PARTITION BY c.wm_yr_wk)              AS week_start,
    c.weekday,
    c.wday,
    c.month,
    c.year,
    c.event_name_1, c.event_type_1, c.event_name_2, c.event_type_2,
    (c.event_name_1 IS NOT NULL OR c.event_name_2 IS NOT NULL) AS is_event,
    c.snap_CA, c.snap_TX, c.snap_WI,
    CAST(substr(c.d, 3) AS INTEGER) <= hist.last_d          AS in_sales_history
FROM raw_calendar c CROSS JOIN hist
ORDER BY c.date;

-- ---------------------------------------------------------------- dim_week
-- One row per fiscal week in the sales history. month_key assigns each week to
-- the calendar month of its 4th day (majority-of-days rule) for the S&OP monthly view.
CREATE OR REPLACE TABLE dim_week AS
SELECT
    wm_yr_wk,
    min(date)                                   AS week_start,
    max(date)                                   AS week_end,
    count(*)                                    AS n_days,
    count(*) = 7                                AS is_complete,
    strftime(min(date) + INTERVAL 3 DAY, '%Y-%m') AS month_key,
    CAST(sum(is_event::INTEGER) AS INTEGER)                      AS event_days,
    string_agg(DISTINCT event_name_1, ', ')     AS event_names,
    CAST(sum(snap_CA) AS INTEGER)                                AS snap_days_CA,
    CAST(sum(snap_TX) AS INTEGER)                                AS snap_days_TX,
    CAST(sum(snap_WI) AS INTEGER)                                AS snap_days_WI
FROM dim_calendar
WHERE in_sales_history
GROUP BY wm_yr_wk
ORDER BY wm_yr_wk;

-- ---------------------------------------------------------------- dim_store
-- Fictional network: each state's stores are replenished by one regional DC.
CREATE OR REPLACE TABLE dim_store AS
SELECT DISTINCT
    store_id,
    state_id,
    'DC_' || state_id AS dc_id
FROM raw_sales_wide
ORDER BY store_id;

-- ---------------------------------------------------------------- dim_item
CREATE OR REPLACE TABLE dim_item AS
SELECT DISTINCT item_id, dept_id, cat_id
FROM raw_sales_wide
ORDER BY item_id;

-- ---------------------------------------------------------------- item_store_launch
CREATE OR REPLACE TABLE item_store_launch AS
SELECT
    p.item_id,
    p.store_id,
    min(p.wm_yr_wk)  AS launch_wm_yr_wk,
    min(w.week_start) AS launch_date
FROM raw_sell_prices p
JOIN dim_week w USING (wm_yr_wk)
GROUP BY p.item_id, p.store_id;

-- ---------------------------------------------------------------- fact_sales_daily
-- Grain: item x store x day (full sales history). Long format via UNPIVOT.
CREATE OR REPLACE TABLE fact_sales_daily AS
WITH long AS (
    UNPIVOT (SELECT item_id, store_id, COLUMNS('^d_[0-9]+$') FROM raw_sales_wide)
    ON COLUMNS('^d_[0-9]+$')
    INTO NAME d VALUE units
)
SELECT
    l.item_id,
    l.store_id,
    s.dc_id,
    c.date,
    c.wm_yr_wk,
    CAST(l.units AS INTEGER)                              AS units,
    p.sell_price,
    CAST(l.units AS INTEGER) * p.sell_price               AS revenue,
    coalesce(c.date >= la.launch_date, false)             AS is_launched,
    p.sell_price IS NULL                                  AS price_missing
FROM long l
JOIN dim_calendar c          ON c.d = l.d
JOIN dim_store s             ON s.store_id = l.store_id
LEFT JOIN item_store_launch la ON la.item_id = l.item_id AND la.store_id = l.store_id
LEFT JOIN raw_sell_prices p  ON p.item_id = l.item_id AND p.store_id = l.store_id
                            AND p.wm_yr_wk = c.wm_yr_wk
ORDER BY l.item_id, l.store_id, c.date;

-- =============================================================================
-- 01_load_raw.sql — load the three M5 CSVs into DuckDB as typed raw tables.
-- Source: M5 Forecasting - Accuracy (Walmart), Kaggle.
-- {{RAW_DIR}} is substituted by scripts/01_build_warehouse.py.
-- Column headers are validated in Python before this script runs.
-- =============================================================================

-- Calendar: one row per day, incl. events and SNAP (food-assistance) days by state.
CREATE OR REPLACE TABLE raw_calendar AS
SELECT *
FROM read_csv('{{RAW_DIR}}/calendar.csv',
    header = true,
    columns = {
        'date': 'DATE', 'wm_yr_wk': 'INTEGER', 'weekday': 'VARCHAR',
        'wday': 'TINYINT', 'month': 'TINYINT', 'year': 'SMALLINT', 'd': 'VARCHAR',
        'event_name_1': 'VARCHAR', 'event_type_1': 'VARCHAR',
        'event_name_2': 'VARCHAR', 'event_type_2': 'VARCHAR',
        'snap_CA': 'TINYINT', 'snap_TX': 'TINYINT', 'snap_WI': 'TINYINT'
    });

-- Weekly shelf price per item-store. A row exists only once the item is sold in the store.
CREATE OR REPLACE TABLE raw_sell_prices AS
SELECT *
FROM read_csv('{{RAW_DIR}}/sell_prices.csv',
    header = true,
    columns = {
        'store_id': 'VARCHAR', 'item_id': 'VARCHAR',
        'wm_yr_wk': 'INTEGER', 'sell_price': 'DOUBLE'
    });

-- Daily unit sales, wide: 6 id columns + one column per day (d_1 ... d_N).
CREATE OR REPLACE TABLE raw_sales_wide AS
SELECT *
FROM read_csv('{{RAW_DIR}}/sales_train_evaluation.csv',
    header = true,
    sample_size = -1);

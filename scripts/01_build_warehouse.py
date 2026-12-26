"""Phase 1 — build the DuckDB warehouse from the raw M5 CSVs.

Runs sql/01..04 in order, enforces data-quality checks, exports the
analysis-ready tables to data/processed/*.parquet, and writes
docs/data_profile.md (every count in it is read from the warehouse).

Usage:
    .venv/bin/python scripts/01_build_warehouse.py
"""
from __future__ import annotations

import csv
import sys
import time
from datetime import datetime, timezone

import duckdb

import config as C

SQL_SCRIPTS = [
    "01_load_raw.sql",
    "02_reshape_sales.sql",
    "03_weekly_demand.sql",
    "04_kpis.sql",
]

EXPORT_TABLES = [
    "dim_calendar", "dim_week", "dim_store", "dim_item", "item_store_launch",
    "fact_demand_daily_dc", "fact_demand_weekly_store", "fact_demand_weekly_dc",
    "fact_price_weekly",
    "kpi_item_store_profile", "kpi_category_summary", "kpi_store_summary",
    "kpi_dc_weekly", "kpi_category_weekly", "dq_checks",
]


# ----------------------------------------------------------------------------- checks
def check_raw_files() -> None:
    missing = [f for f in C.RAW_FILES.values() if not (C.RAW_DIR / f).exists()]
    if missing:
        sys.exit(
            f"Missing raw files in {C.RAW_DIR}: {', '.join(missing)}\n"
            f"Download them from {C.DATA_SOURCE} (Kaggle account required) "
            f"and unzip into data/raw/."
        )


def read_header(path) -> list[str]:
    with open(path, newline="") as fh:
        return next(csv.reader(fh))


def validate_headers() -> None:
    cal = read_header(C.RAW_DIR / C.RAW_FILES["calendar"])
    if cal != C.CALENDAR_COLUMNS:
        sys.exit(f"calendar.csv columns differ from contract:\n  got      {cal}\n  expected {C.CALENDAR_COLUMNS}")
    prices = read_header(C.RAW_DIR / C.RAW_FILES["sell_prices"])
    if prices != C.SELL_PRICES_COLUMNS:
        sys.exit(f"sell_prices.csv columns differ from contract:\n  got {prices}")
    sales = read_header(C.RAW_DIR / C.RAW_FILES["sales"])
    ids, days = sales[:6], sales[6:]
    if ids != C.SALES_ID_COLUMNS:
        sys.exit(f"sales file id columns differ from contract:\n  got {ids}")
    expected_days = [f"d_{i}" for i in range(1, len(days) + 1)]
    if days != expected_days:
        sys.exit("sales file day columns are not a contiguous d_1..d_N sequence")
    print(f"  headers OK: calendar {len(cal)} cols, sell_prices {len(prices)} cols, "
          f"sales {len(sales)} cols (6 id + {len(days)} days)")


# ----------------------------------------------------------------------------- build
def run_sql(con: duckdb.DuckDBPyConnection) -> None:
    raw_dir = C.RAW_DIR.resolve().as_posix().replace("'", "''")
    for name in SQL_SCRIPTS:
        t0 = time.time()
        sql = (C.SQL_DIR / name).read_text().replace("{{RAW_DIR}}", raw_dir)
        con.execute(sql)
        print(f"  {name:<24} {time.time() - t0:6.1f}s")


def enforce_dq(con: duckdb.DuckDBPyConnection):
    dq = con.execute("""
        SELECT check_name, severity, observed, expected, observed = expected AS passed
        FROM dq_checks
    """).df()
    for r in dq.itertuples():
        flag = "PASS" if r.passed else ("FAIL" if r.severity == "error" else "NOTE")
        print(f"  [{flag}] {r.check_name}: observed {r.observed:,.0f}, expected {r.expected:,.0f}")
    failed = dq[(~dq.passed) & (dq.severity == "error")]
    if len(failed):
        sys.exit(f"{len(failed)} data-quality check(s) failed; see above.")
    return dq


def export_parquet(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    counts = {}
    for t in EXPORT_TABLES:
        path = (C.PROCESSED_DIR / f"{t}.parquet").as_posix().replace("'", "''")
        con.execute(f"COPY {t} TO '{path}' (FORMAT parquet, COMPRESSION zstd)")
        counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    return counts


# ----------------------------------------------------------------------------- profile doc
def md_table(df, floatfmt: dict[str, str] | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, row):
            if c in floatfmt:
                cells.append(format(v, floatfmt[c]))
            elif isinstance(v, (int,)) or (hasattr(v, "is_integer") and float(v).is_integer()):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_profile(con: duckdb.DuckDBPyConnection, dq, counts: dict[str, int]) -> None:
    q = lambda s: con.execute(s).fetchone()  # noqa: E731
    raw = {
        "calendar.csv": q("SELECT count(*) FROM raw_calendar")[0],
        "sell_prices.csv": q("SELECT count(*) FROM raw_sell_prices")[0],
        "sales_train_evaluation.csv": q("SELECT count(*) FROM raw_sales_wide")[0],
    }
    raw_cols = {
        "calendar.csv": q("SELECT count(*) FROM (DESCRIBE raw_calendar)")[0],
        "sell_prices.csv": q("SELECT count(*) FROM (DESCRIBE raw_sell_prices)")[0],
        "sales_train_evaluation.csv": q("SELECT count(*) FROM (DESCRIBE raw_sales_wide)")[0],
    }
    cal_min, cal_max = q("SELECT min(date), max(date) FROM dim_calendar")
    hist_min, hist_max, hist_days = q(
        "SELECT min(date), max(date), count(*) FROM dim_calendar WHERE in_sales_history")
    n_items, n_depts, n_cats = q("SELECT count(*), count(DISTINCT dept_id), count(DISTINCT cat_id) FROM dim_item")
    n_stores, n_states = q("SELECT count(*), count(DISTINCT state_id) FROM dim_store")
    n_weeks, n_complete = q("SELECT count(*), sum(is_complete::INT) FROM dim_week")
    partial = con.execute("SELECT week_start, n_days FROM dim_week WHERE NOT is_complete").fetchall()
    wk_min, wk_max = q("SELECT min(week_start), max(week_start) FROM dim_week WHERE is_complete")
    launched_share = q("SELECT avg(is_launched::INT) FROM fact_sales_daily")[0]
    zero_share = q("SELECT avg((units = 0)::INT) FROM fact_sales_daily WHERE is_launched")[0]
    late_launch = q("SELECT count(*) FROM item_store_launch WHERE launch_date > (SELECT min(date) FROM dim_calendar)")[0]

    cat = con.execute("SELECT cat_id, n_items, n_item_stores, units, revenue, revenue_share, zero_day_share "
                      "FROM kpi_category_summary").df()
    store = con.execute("SELECT store_id, state_id, dc_id, n_items_ranged, units, revenue, revenue_share "
                        "FROM kpi_store_summary").df()
    dq_out = dq.assign(result=dq.passed.map({True: "pass", False: "see note"}))[
        ["check_name", "severity", "observed", "expected", "result"]]

    partial_txt = ", ".join(f"{d} ({n} days)" for d, n in partial) or "none"
    lines = [
        "# Data profile (auto-generated)",
        "",
        f"_Generated by `scripts/01_build_warehouse.py` on "
        f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Do not edit by hand._",
        "",
        f"Source: {C.DATA_SOURCE}. Presented in this project under the fictional retailer name "
        f"{C.COMPANY}.",
        "",
        "## Raw files",
        "",
        "| file | rows | columns |",
        "|---|---|---|",
        *[f"| `{f}` | {raw[f]:,} | {raw_cols[f]:,} |" for f in raw],
        "",
        "## Coverage",
        "",
        f"- Calendar: {cal_min} to {cal_max} ({q('SELECT count(*) FROM dim_calendar')[0]:,} days).",
        f"- Sales history: {hist_min} to {hist_max} ({hist_days:,} days). Calendar days after "
        f"{hist_max} have no sales and are excluded.",
        f"- Products: {n_items:,} items in {n_depts} departments and {n_cats} categories; "
        f"{n_stores} stores in {n_states} states; {raw['sales_train_evaluation.csv']:,} item-store series.",
        f"- Fiscal weeks (Sat–Fri) in history: {n_weeks}, of which {n_complete} complete "
        f"({wk_min} to {wk_max} week starts). Partial weeks dropped from weekly tables: {partial_txt}.",
        f"- Item-stores launched after the first calendar week (first price record later): "
        f"{late_launch:,}. Share of item-store-days that are post-launch: {launched_share:.1%}.",
        f"- Share of post-launch item-store-days with zero sales: {zero_share:.1%} "
        f"(includes true zero demand and suspected stockouts; see Phase 2).",
        "",
        "## Data-quality checks",
        "",
        md_table(dq_out, {"observed": ",.0f", "expected": ",.0f"}),
        "",
        "## Category summary (post-launch days, full history)",
        "",
        md_table(cat, {"revenue": ",.0f", "revenue_share": ".1%", "zero_day_share": ".1%"}),
        "",
        "## Store summary",
        "",
        md_table(store, {"revenue": ",.0f", "revenue_share": ".1%"}),
        "",
        "## Warehouse tables exported to `data/processed/`",
        "",
        "| table | rows |",
        "|---|---|",
        *[f"| `{t}` | {n:,} |" for t, n in counts.items()],
        f"| `fact_sales_daily` (warehouse only, not exported) | "
        f"{q('SELECT count(*) FROM fact_sales_daily')[0]:,} |",
        "",
    ]
    C.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (C.DOCS_DIR / "data_profile.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- main
def main() -> None:
    t_start = time.time()
    print(f"Raw dir:   {C.RAW_DIR}\nWarehouse: {C.WAREHOUSE}")
    check_raw_files()
    validate_headers()

    C.WAREHOUSE.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(C.WAREHOUSE))
    print("Running SQL:")
    run_sql(con)
    print("Data-quality checks:")
    dq = enforce_dq(con)
    print("Exporting Parquet ...")
    counts = export_parquet(con)
    write_profile(con, dq, counts)
    con.execute("CHECKPOINT")
    con.close()
    print(f"Wrote {C.DOCS_DIR / 'data_profile.md'}")
    print(f"Done in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

"""Phase 2a — store closures, suspected stockouts (censored demand), clean demand.

M5 has no inventory data, so a zero-sale day can be "no demand" or "no stock".
This script separates the two statistically, at item x store x day level:

1. Store-closed days: store total units < STORE_CLOSED_SHARE x the store's
   median daily units (e.g. Christmas). Excluded from demand entirely.
2. Zero runs: consecutive zero-sale open days per item-store (gaps-and-islands).
3. Each run is tested against the item-store's own baseline: p0 = smoothed share
   of zero-sale days in the BASELINE_DAYS open days before the run (or after it,
   if the run starts too close to launch). A run of L days is flagged when
   p0 ** L < STOCKOUT_ALPHA, i.e. it is very unlikely to be ordinary zero demand.
4. Flagged runs <= MAX_STOCKOUT_DAYS are stockouts: demand is imputed at the
   baseline daily rate. Longer flagged runs are out-of-assortment periods and
   are excluded like pre-launch days.

Outputs (warehouse + data/processed/*.parquet):
    store_closed_days, zero_runs, fact_demand_daily_dc_clean,
    fact_demand_weekly_dc_clean, kpi_item_store_censoring
and docs/stockout_profile.md (auto-generated).
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone

import pandas as pd

import config as C
from common import connect, md_table, windows


def build(con) -> None:
    W, MINB = C.BASELINE_DAYS, C.MIN_BASELINE_DAYS
    log_alpha = math.log10(C.STOCKOUT_ALPHA)

    steps = {
        "store_closed_days": f"""
            CREATE OR REPLACE TABLE store_closed_days AS
            WITH s AS (SELECT store_id, date, sum(units) AS units FROM fact_sales_daily GROUP BY ALL),
                 m AS (SELECT store_id, median(units) AS med FROM s GROUP BY ALL)
            SELECT s.store_id, s.date, CAST(s.units AS BIGINT) AS units,
                   s.units / m.med AS share_of_median
            FROM s JOIN m USING (store_id)
            WHERE s.units < {C.STORE_CLOSED_SHARE} * m.med
            ORDER BY s.date, s.store_id""",

        # Open (launched, store not closed) item-store days with a contiguous index
        # and running sums, so any window's zeros/units are a difference of two rows.
        "stg_open_days": """
            CREATE OR REPLACE TABLE stg_open_days AS
            SELECT f.item_id, f.store_id, f.date, f.wm_yr_wk, f.units,
                   row_number()               OVER w AS idx,
                   sum(f.units)               OVER w AS cum_units,
                   sum((f.units = 0)::INT)    OVER w AS cum_zero
            FROM fact_sales_daily f
            ANTI JOIN store_closed_days c ON c.store_id = f.store_id AND c.date = f.date
            WHERE f.is_launched
            WINDOW w AS (PARTITION BY f.item_id, f.store_id ORDER BY f.date
                         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)""",

        "zero_runs": f"""
            CREATE OR REPLACE TABLE zero_runs AS
            WITH runs AS (
                SELECT item_id, store_id,
                       min(idx) AS s, max(idx) AS e,
                       min(date) AS start_date, max(date) AS end_date,
                       count(*) AS run_days
                FROM (SELECT item_id, store_id, idx, date,
                             idx - row_number() OVER (PARTITION BY item_id, store_id ORDER BY idx) AS k
                      FROM stg_open_days WHERE units = 0)
                GROUP BY item_id, store_id, k
            ),
            n AS (SELECT item_id, store_id, max(idx) AS n_days FROM stg_open_days GROUP BY ALL),
            r AS (
                SELECT runs.*, n.n_days,
                       least({W}, s - 1)              AS n_pre,
                       least({W}, n.n_days - e)       AS n_post
                FROM runs JOIN n USING (item_id, store_id)
            ),
            stats AS (
                SELECT r.*,
                       pb.cum_zero  - coalesce(pa.cum_zero, 0)  AS zeros_pre,
                       pb.cum_units - coalesce(pa.cum_units, 0) AS units_pre,
                       qb.cum_zero  - qa.cum_zero               AS zeros_post,
                       qb.cum_units - qa.cum_units              AS units_post
                FROM r
                LEFT JOIN stg_open_days pb ON pb.item_id = r.item_id AND pb.store_id = r.store_id AND pb.idx = r.s - 1
                LEFT JOIN stg_open_days pa ON pa.item_id = r.item_id AND pa.store_id = r.store_id AND pa.idx = r.s - 1 - {W}
                LEFT JOIN stg_open_days qb ON qb.item_id = r.item_id AND qb.store_id = r.store_id AND qb.idx = r.e + r.n_post
                LEFT JOIN stg_open_days qa ON qa.item_id = r.item_id AND qa.store_id = r.store_id AND qa.idx = r.e
            ),
            base AS (
                SELECT *,
                    CASE WHEN n_pre  >= {MINB} THEN 'pre'
                         WHEN n_post >= {MINB} THEN 'post' END                 AS baseline_side,
                    CASE WHEN n_pre >= {MINB} THEN n_pre     WHEN n_post >= {MINB} THEN n_post     END AS baseline_days,
                    CASE WHEN n_pre >= {MINB} THEN zeros_pre WHEN n_post >= {MINB} THEN zeros_post END AS baseline_zero_days,
                    CASE WHEN n_pre >= {MINB} THEN units_pre WHEN n_post >= {MINB} THEN units_post END AS baseline_units
                FROM stats
            ),
            scored AS (
                SELECT *,
                    (baseline_zero_days + 0.5) / (baseline_days + 1.0)          AS p0,
                    run_days * log10((baseline_zero_days + 0.5) / (baseline_days + 1.0)) AS log10_p_run,
                    baseline_units::DOUBLE / baseline_days                      AS baseline_rate
                FROM base
            )
            SELECT item_id, store_id, s, e, start_date, end_date, run_days,
                   e = n_days                                   AS is_open_ended,
                   baseline_side, baseline_days, baseline_zero_days, baseline_units,
                   p0, log10_p_run, baseline_rate,
                   coalesce(log10_p_run < {log_alpha}, false)   AS flagged,
                   CASE WHEN NOT coalesce(log10_p_run < {log_alpha}, false) THEN NULL
                        WHEN run_days <= {C.MAX_STOCKOUT_DAYS} THEN 'stockout'
                        ELSE 'out_of_assortment' END            AS run_class
            FROM scored
            ORDER BY item_id, store_id, s""",

        # Day-level status for every open item-store day.
        "stg_day_status": """
            CREATE OR REPLACE TABLE stg_day_status AS
            WITH flagged_days AS (
                SELECT item_id, store_id, unnest(range(s, e + 1)) AS idx, run_class, baseline_rate
                FROM zero_runs WHERE flagged
            )
            SELECT d.item_id, d.store_id, st.dc_id, d.date, d.wm_yr_wk, d.units,
                   coalesce(fd.run_class, 'open')                                    AS status,
                   CASE WHEN fd.run_class = 'stockout' THEN fd.baseline_rate
                        WHEN fd.run_class = 'out_of_assortment' THEN 0
                        ELSE d.units END                                             AS units_adj
            FROM stg_open_days d
            JOIN dim_store st USING (store_id)
            LEFT JOIN flagged_days fd USING (item_id, store_id, idx)""",

        "fact_demand_daily_dc_clean": """
            CREATE OR REPLACE TABLE fact_demand_daily_dc_clean AS
            SELECT item_id, dc_id, date, wm_yr_wk,
                   CAST(sum(units) FILTER (WHERE status <> 'out_of_assortment') AS BIGINT) AS units,
                   sum(units_adj)                                                AS units_adj,
                   count(*) FILTER (WHERE status <> 'out_of_assortment')         AS active_store_days,
                   count(*) FILTER (WHERE status = 'stockout')                   AS stockout_store_days
            FROM stg_day_status
            GROUP BY item_id, dc_id, date, wm_yr_wk
            HAVING count(*) FILTER (WHERE status <> 'out_of_assortment') > 0
            ORDER BY item_id, dc_id, date""",

        # Planning grain. units = observed; units_adj = observed + imputed stockout demand.
        "fact_demand_weekly_dc_clean": """
            CREATE OR REPLACE TABLE fact_demand_weekly_dc_clean AS
            SELECT d.item_id, d.dc_id, d.wm_yr_wk, w.week_start,
                   CAST(sum(d.units) AS BIGINT)            AS units,
                   sum(d.units_adj)                        AS units_adj,
                   CAST(sum(d.active_store_days) AS INTEGER)   AS active_store_days,
                   CAST(sum(d.stockout_store_days) AS INTEGER) AS stockout_store_days,
                   sum(d.stockout_store_days)::DOUBLE / sum(d.active_store_days) AS censored_share,
                   p.sell_price,
                   p.revenue
            FROM fact_demand_daily_dc_clean d
            JOIN dim_week w USING (wm_yr_wk)
            LEFT JOIN fact_demand_weekly_dc p USING (item_id, dc_id, wm_yr_wk)
            WHERE w.is_complete
            GROUP BY d.item_id, d.dc_id, d.wm_yr_wk, w.week_start, p.sell_price, p.revenue
            ORDER BY d.item_id, d.dc_id, d.wm_yr_wk""",

        "kpi_item_store_censoring": """
            CREATE OR REPLACE TABLE kpi_item_store_censoring AS
            SELECT s.item_id, i.cat_id, s.store_id, s.dc_id,
                   count(*)                                             AS open_days,
                   count(*) FILTER (WHERE status = 'stockout')          AS stockout_days,
                   count(*) FILTER (WHERE status = 'out_of_assortment') AS out_of_assortment_days,
                   sum(units)                                           AS units,
                   sum(units_adj) FILTER (WHERE status <> 'out_of_assortment') AS units_adj
            FROM stg_day_status s JOIN dim_item i USING (item_id)
            GROUP BY s.item_id, i.cat_id, s.store_id, s.dc_id""",
    }
    for name, sql in steps.items():
        t0 = time.time()
        con.execute(sql)
        print(f"  {name:<30} {time.time() - t0:6.1f}s")


def checks(con) -> None:
    obs_open = con.execute("SELECT sum(units) FROM stg_open_days").fetchone()[0]
    obs_launched = con.execute("SELECT sum(units) FROM fact_sales_daily WHERE is_launched").fetchone()[0]
    closed_units = con.execute("SELECT sum(units) FROM store_closed_days").fetchone()[0] or 0
    # units on closed days are dropped; nothing else may be lost
    assert obs_open + con.execute("""
        SELECT coalesce(sum(f.units), 0) FROM fact_sales_daily f
        JOIN store_closed_days c USING (store_id, date) WHERE f.is_launched""").fetchone()[0] == obs_launched
    daily = con.execute("SELECT sum(units) FROM fact_demand_daily_dc_clean").fetchone()[0]
    assert daily == obs_open, "daily DC clean units must equal open observed units"
    bad = con.execute("SELECT count(*) FROM zero_runs WHERE flagged AND baseline_days IS NULL").fetchone()[0]
    assert bad == 0
    print(f"  checks OK (units on closed store-days dropped: {closed_units:,})")


def report(con) -> pd.DataFrame:
    win = windows(con)
    q = lambda s: con.execute(s).df()  # noqa: E731

    closed = q("SELECT strftime(date, '%Y-%m-%d') AS date, count(*) AS stores_closed, string_agg(store_id, ', ' ORDER BY store_id) AS stores, "
               "round(max(share_of_median) * 100, 1) AS max_pct_of_normal FROM store_closed_days GROUP BY 1 ORDER BY 1")

    totals = con.execute("""
        SELECT count(*) AS open_days,
               count(*) FILTER (WHERE status = 'stockout') AS stockout_days,
               count(*) FILTER (WHERE status = 'out_of_assortment') AS ooa_days,
               count(*) FILTER (WHERE units = 0) AS zero_days,
               sum(units) AS units,
               sum(units_adj) FILTER (WHERE status = 'stockout') AS imputed
        FROM stg_day_status""").fetchone()
    open_days, so_days, ooa_days, zero_days, units, imputed = totals
    runs = con.execute("""
        SELECT count(*), count(*) FILTER (WHERE flagged),
               count(*) FILTER (WHERE run_class = 'stockout'),
               count(*) FILTER (WHERE run_class = 'out_of_assortment'),
               count(*) FILTER (WHERE run_class = 'out_of_assortment' AND is_open_ended),
               count(*) FILTER (WHERE baseline_days IS NULL)
        FROM zero_runs""").fetchone()

    by_cat = q("""
        SELECT i.cat_id AS category,
               count(*) AS open_days,
               round(100.0 * avg((units = 0)::INT), 1) AS zero_day_pct,
               round(100.0 * avg((status = 'stockout')::INT), 2) AS stockout_day_pct,
               round(100.0 * avg((status = 'out_of_assortment')::INT), 2) AS out_of_assortment_pct,
               round(100.0 * sum(units_adj) FILTER (WHERE status = 'stockout') / sum(units), 2) AS imputed_pct_of_observed
        FROM stg_day_status JOIN dim_item i USING (item_id)
        GROUP BY i.cat_id ORDER BY i.cat_id""")

    # Stockout rate in the evaluation year, by velocity band (item-store mean daily units)
    by_vel = q(f"""
        WITH v AS (SELECT item_id, store_id, avg(units) AS rate FROM stg_day_status
                   WHERE status = 'open' AND date < DATE '{win.eval_start}' GROUP BY ALL)
        SELECT CASE WHEN rate < 0.25 THEN '1: < 0.25 / day'
                    WHEN rate < 1    THEN '2: 0.25–1 / day'
                    WHEN rate < 5    THEN '3: 1–5 / day'
                    ELSE '4: >= 5 / day' END AS velocity_band,
               count(DISTINCT (d.item_id, d.store_id)) AS item_stores,
               round(100.0 * avg((d.status = 'stockout')::INT), 2) AS stockout_day_pct,
               round(100.0 * avg((d.units = 0)::INT), 1) AS zero_day_pct
        FROM stg_day_status d JOIN v USING (item_id, store_id)
        WHERE d.date >= DATE '{win.eval_start}' AND d.status <> 'out_of_assortment'
        GROUP BY 1 ORDER BY 1""")

    sens_rows = []
    for a in C.STOCKOUT_ALPHA_SENSITIVITY:
        la = math.log10(a)
        r = con.execute(f"""
            SELECT count(*) FILTER (WHERE log10_p_run < {la}),
                   sum(run_days) FILTER (WHERE log10_p_run < {la} AND run_days <= {C.MAX_STOCKOUT_DAYS}),
                   sum(run_days) FILTER (WHERE log10_p_run < {la} AND run_days >  {C.MAX_STOCKOUT_DAYS}),
                   sum(run_days * baseline_rate) FILTER (WHERE log10_p_run < {la} AND run_days <= {C.MAX_STOCKOUT_DAYS})
            FROM zero_runs""").fetchone()
        sens_rows.append({"alpha": f"{a:g}" + (" (used)" if a == C.STOCKOUT_ALPHA else ""),
                          "flagged_runs": r[0],
                          "stockout_day_pct": 100 * (r[1] or 0) / open_days,
                          "out_of_assortment_day_pct": 100 * (r[2] or 0) / open_days,
                          "imputed_units_pct": 100 * (r[3] or 0) / units})
    sens = pd.DataFrame(sens_rows)
    max_rows = []
    for m in [28, 56, 84]:
        r = con.execute(f"""
            SELECT sum(run_days) FILTER (WHERE flagged AND run_days <= {m}),
                   sum(run_days) FILTER (WHERE flagged AND run_days >  {m}),
                   sum(run_days * baseline_rate) FILTER (WHERE flagged AND run_days <= {m})
            FROM zero_runs""").fetchone()
        max_rows.append({"max_stockout_days": f"{m}" + (" (used)" if m == C.MAX_STOCKOUT_DAYS else ""),
                         "stockout_day_pct": 100 * (r[0] or 0) / open_days,
                         "out_of_assortment_day_pct": 100 * (r[1] or 0) / open_days,
                         "imputed_units_pct": 100 * (r[2] or 0) / units})
    sens_max = pd.DataFrame(max_rows)

    lines = [
        "# Stockout / censored-demand profile (auto-generated)",
        "",
        f"_Generated by `scripts/02_stockout_detection.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
        "Do not edit by hand._",
        "",
        "Parameters (from `scripts/config.py`): "
        f"store closed if units < {C.STORE_CLOSED_SHARE:.0%} of the store's median day; "
        f"baseline window {C.BASELINE_DAYS} open days (min {C.MIN_BASELINE_DAYS}); "
        f"alpha = {C.STOCKOUT_ALPHA:g}; stockout if flagged run <= {C.MAX_STOCKOUT_DAYS} days, "
        "else out of assortment.",
        "",
        "## Store-closed days",
        "",
        md_table(closed, {"max_pct_of_normal": ".1f"}),
        "",
        "## Zero runs and flags (full history, launched open item-store-days)",
        "",
        f"- Open item-store-days: {open_days:,}; with zero sales: {zero_days:,} ({zero_days / open_days:.1%}).",
        f"- Zero-sale runs: {runs[0]:,}; flagged: {runs[1]:,} "
        f"({runs[2]:,} stockouts, {runs[3]:,} out-of-assortment, of which {runs[4]:,} run to the end of history).",
        f"- Runs that could not be assessed (no baseline of {C.MIN_BASELINE_DAYS}+ open days either side): {runs[5]:,}.",
        f"- Stockout item-store-days: {so_days:,} ({so_days / open_days:.2%} of open days); "
        f"out-of-assortment days: {ooa_days:,} ({ooa_days / open_days:.2%}).",
        f"- Imputed (lost) demand on stockout days: {imputed:,.0f} units = "
        f"{imputed / units:.2%} of observed units sold.",
        "",
        "## By category",
        "",
        md_table(by_cat, {"zero_day_pct": ".1f", "stockout_day_pct": ".2f",
                          "out_of_assortment_pct": ".2f", "imputed_pct_of_observed": ".2f"}),
        "",
        f"## Evaluation year ({win.eval_start} to {win.eval_end} week starts): stockout days by velocity",
        "",
        "Velocity = item-store mean daily units on open days before the evaluation year.",
        "",
        md_table(by_vel, {"stockout_day_pct": ".2f", "zero_day_pct": ".1f"}),
        "",
        "## Sensitivity to alpha",
        "",
        md_table(sens, {"stockout_day_pct": ".2f", "out_of_assortment_day_pct": ".2f",
                        "imputed_units_pct": ".2f"}),
        "",
        "## Sensitivity to the stockout / out-of-assortment cut-off (alpha as used)",
        "",
        md_table(sens_max, {"stockout_day_pct": ".2f", "out_of_assortment_day_pct": ".2f",
                            "imputed_units_pct": ".2f"}),
        "",
    ]
    (C.DOCS_DIR / "stockout_profile.md").write_text("\n".join(lines))
    return by_vel


def figures(con, by_vel: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import plot_style as P
    P.apply()
    win = windows(con)

    # 1) Worked example: a fast mover with a flagged stockout in the segmentation window
    ex = con.execute(f"""
        SELECT item_id, store_id, start_date, end_date, run_days, baseline_rate, p0
        FROM zero_runs
        WHERE run_class = 'stockout' AND baseline_side = 'pre'
          AND baseline_rate BETWEEN 8 AND 20 AND run_days BETWEEN 7 AND 14
          AND start_date BETWEEN DATE '{win.seg_start}' AND DATE '{win.seg_end}'
        ORDER BY p0, item_id, store_id LIMIT 1""").fetchone()
    item, store, start, end, run_days, rate, p0 = ex
    days = con.execute(f"""
        SELECT date, units, status FROM stg_day_status
        WHERE item_id = '{item}' AND store_id = '{store}'
          AND date BETWEEN DATE '{start}' - INTERVAL 70 DAY AND DATE '{end}' + INTERVAL 45 DAY
        ORDER BY date""").df()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    flagged = days["status"].eq("stockout")
    span_id = (flagged != flagged.shift()).cumsum()
    for _, g in days[flagged].groupby(span_id[flagged]):
        ax.axvspan(g["date"].min() - pd.Timedelta(hours=12), g["date"].max() + pd.Timedelta(hours=12),
                   color=P.CRITICAL, alpha=0.10, lw=0)
    ax.plot(days["date"], days["units"], color=P.SERIES[0], lw=1.6)
    ax.hlines(rate, pd.Timestamp(start), pd.Timestamp(end), colors=P.INK_2, linestyles=(0, (6, 4)), lw=1.5)
    top = days["units"].max() * 1.5
    ax.annotate(f"Flagged stockout: {run_days} days of zero sales\n"
                f"chance as ordinary demand: {p0:.2f}^{run_days} = {p0 ** run_days:.0e}\n"
                f"imputed at baseline {rate:.1f} units/day (dashed)",
                xy=(pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2, rate),
                xytext=(pd.Timestamp(end) + pd.Timedelta(days=4), top * 0.97),
                fontsize=9, color=P.INK, va="top", ha="left",
                arrowprops=dict(arrowstyle="-", color=P.INK_2, lw=1, shrinkA=2, shrinkB=4))
    ax.set_ylim(0, top)
    ax.set_ylabel("Units sold per day")
    ax.margins(x=0.01)
    P.header(fig, "Zero sales on a fast mover are a stockout, not missing demand",
             f"Daily unit sales, item {item} at store {store} (shaded: run flagged by the detection rule)")
    P.footnote(fig, P.SOURCE_NOTE + " Store-closed days (e.g., Christmas) are removed before detection.")
    P.save(fig, "stockout_example.png")

    # 2) Stockout-day share by velocity band, evaluation year
    v = by_vel.copy()
    v["label"] = v["velocity_band"].str.split(": ").str[1]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.bar(v["label"], v["stockout_day_pct"], width=0.4, color=P.SERIES[0])
    for b, val in zip(bars, v["stockout_day_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.1f}%", ha="center", va="bottom",
                fontsize=9.5, color=P.INK)
    ax.set_ylabel("Stockout days, % of open days")
    ax.set_xlabel("Item-store velocity (average units per day before the evaluation year)")
    ax.set_ylim(0, v["stockout_day_pct"].max() * 1.25)
    P.header(fig, "Fast movers stock out most often",
             f"Suspected stockout days by velocity, evaluation year ({win.eval_start:%b %Y}–{win.eval_end:%b %Y})")
    P.footnote(fig, P.SOURCE_NOTE + " Short gaps are easier to detect on fast movers, so slow-mover rates are a floor.")
    P.save(fig, "stockout_by_velocity.png")


def export(con) -> None:
    for t in ["store_closed_days", "zero_runs", "fact_demand_daily_dc_clean",
              "fact_demand_weekly_dc_clean", "kpi_item_store_censoring"]:
        path = (C.PROCESSED_DIR / f"{t}.parquet").as_posix()
        con.execute(f"COPY {t} TO '{path}' (FORMAT parquet, COMPRESSION zstd)")


def main() -> None:
    t0 = time.time()
    con = connect()
    print("Building stockout tables:")
    build(con)
    checks(con)
    by_vel = report(con)
    figures(con, by_vel)
    export(con)
    con.execute("DROP TABLE stg_open_days")
    con.execute("CHECKPOINT")
    con.close()
    print(f"Wrote {C.DOCS_DIR / 'stockout_profile.md'}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

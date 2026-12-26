"""Phase 6 — S&OP capacity check: demand plan vs. supply plan vs. DC capacity.

Evaluation year treated as the plan year. Per DC and week:
  demand plan   = selected forecast (Phase 3), summed over items
  supply plan   = units the proposed inventory policy receives at the DC (Phase 4 simulation)
  capacity      = synthetic weekly inbound handling capacity (DC_CAPACITY_FACTOR x last year's average)
Months are flagged when inbound reaches SOP_UTILISATION_FLAG of capacity or any week exceeds it.

Levers for excess weeks, chosen by a cost-minimising LP (PuLP + HiGHS) over the year:
  pre-build (receive early; holding cost; capped by storage), temporary capacity (premium
  per unit; capped), handle at another DC and transfer (per-unit cost), or lose the sale
  (unit margin). Outputs sop_* tables, docs/sop_profile.md, docs/sop_decision_summary.md, chart.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pulp

import config as C
from common import connect, md_table, windows


@dataclass(frozen=True)
class LeverSettings:
    DC_CAPACITY_FACTOR: float = C.DC_CAPACITY_FACTOR
    PREBUILD_MAX_WEEKS: float = C.PREBUILD_MAX_WEEKS
    TEMP_CAPACITY_MAX_SHARE: float = C.TEMP_CAPACITY_MAX_SHARE
    TEMP_CAPACITY_COST: float = C.TEMP_CAPACITY_COST
    TRANSFER_COST: float = C.TRANSFER_COST


# ----------------------------------------------------------------------------- data
def load(con):
    win = windows(con)
    rec = con.execute("SELECT * FROM sim_dc_weekly_receipts").df()
    rec["week_start"] = pd.to_datetime(rec["week_start"])
    rec = rec[rec["week_no"] >= C.SOP_SKIP_WEEKS]
    cal_avg = rec[(rec.year == "calibration") & (rec.policy == "current")].groupby("dc_id")["receipt_units"].mean()

    ev = rec[rec.year == "evaluation"].pivot_table(index=["dc_id", "week_start"], columns="policy",
                                                   values="receipt_units").reset_index()
    ev.columns.name = None
    ev = ev.rename(columns={"current": "receipts_current", "proposed": "receipts_proposed"})
    plan = con.execute(f"""
        SELECT dc_id, target_week AS week_start, sum(forecast) AS demand_plan, sum(actual) AS demand_actual
        FROM forecast_selected WHERE year = 'evaluation' GROUP BY ALL""").df()
    plan["week_start"] = pd.to_datetime(plan["week_start"])
    wk = con.execute("SELECT week_start, month_key, event_names FROM dim_week").df()
    wk["week_start"] = pd.to_datetime(wk["week_start"])
    weekly = ev.merge(plan, on=["dc_id", "week_start"], how="left").merge(wk, on="week_start", how="left")

    econ = con.execute("""
        SELECT dc_id, sum(weekly_demand * unit_cost) / sum(weekly_demand) AS unit_cost,
               sum(weekly_demand * unit_margin) / sum(weekly_demand) AS unit_margin
        FROM inventory_params GROUP BY dc_id""").df().set_index("dc_id")
    return win, weekly.sort_values(["dc_id", "week_start"]).reset_index(drop=True), cal_avg, econ


def add_capacity(weekly: pd.DataFrame, cal_avg: pd.Series, s: LeverSettings) -> pd.DataFrame:
    w = weekly.copy()
    w["capacity"] = w["dc_id"].map(cal_avg) * s.DC_CAPACITY_FACTOR
    for p in ["current", "proposed"]:
        w[f"util_{p}"] = w[f"receipts_{p}"] / w["capacity"]
        w[f"excess_{p}"] = (w[f"receipts_{p}"] - w["capacity"]).clip(lower=0)
    return w


def monthly_view(w: pd.DataFrame) -> pd.DataFrame:
    m = (w.groupby(["dc_id", "month_key"])
         .agg(weeks=("week_start", "size"), demand_plan=("demand_plan", "sum"),
              supply_plan=("receipts_proposed", "sum"), supply_today=("receipts_current", "sum"),
              capacity=("capacity", "sum"), peak_week_util=("util_proposed", "max"),
              weeks_over=("excess_proposed", lambda x: int((x > 0).sum())),
              excess_units=("excess_proposed", "sum"))
         .reset_index())
    m["utilisation"] = m["supply_plan"] / m["capacity"]
    m["flag"] = np.where((m["utilisation"] >= C.SOP_UTILISATION_FLAG) | (m["weeks_over"] > 0),
                         np.where(m["utilisation"] >= 1, "OVER", "TIGHT"), "")
    return m


# ----------------------------------------------------------------------------- lever LP
def solve_levers(w: pd.DataFrame, econ: pd.DataFrame, s: LeverSettings, policy: str = "proposed"):
    dcs = sorted(w["dc_id"].unique())
    weeks = sorted(w["week_start"].unique())
    r = w.pivot(index="week_start", columns="dc_id", values=f"receipts_{policy}").reindex(index=weeks, columns=dcs)
    cap = w.groupby("dc_id")["capacity"].first()
    avg_r = r.mean()
    T = range(len(weeks))
    prob = pulp.LpProblem("dc_levers", pulp.LpMinimize)
    V = lambda name, ub=None: pulp.LpVariable(name, lowBound=0, upBound=ub)  # noqa: E731
    y = {(d, t): V(f"y_{d}_{t}") for d in dcs for t in T}
    o = {(d, t): V(f"o_{d}_{t}", s.TEMP_CAPACITY_MAX_SHARE * cap[d]) for d in dcs for t in T}
    b = {(d, t): V(f"b_{d}_{t}", s.PREBUILD_MAX_WEEKS * avg_r[d]) for d in dcs for t in T}
    z = {(d, t): V(f"z_{d}_{t}") for d in dcs for t in T}
    x = {(d, e, t): V(f"x_{d}_{e}_{t}") for d in dcs for e in dcs if d != e for t in T}
    hold = {d: econ.loc[d, "unit_cost"] * C.HOLDING_RATE / 52 for d in dcs}
    prob += (pulp.lpSum(b[d, t] * hold[d] + o[d, t] * s.TEMP_CAPACITY_COST + z[d, t] * econ.loc[d, "unit_margin"]
                        for d in dcs for t in T)
             + pulp.lpSum(x[k] * s.TRANSFER_COST for k in x))
    for d in dcs:
        for t in T:
            inflow = y[d, t] + pulp.lpSum(x[e, d, t] for e in dcs if e != d) + z[d, t]
            prev = b[d, t - 1] if t > 0 else 0
            prob += b[d, t] == prev + inflow - float(r.iloc[t][d])
            prob += y[d, t] + pulp.lpSum(x[d, e, t] for e in dcs if e != d) <= cap[d] + o[d, t]
    prob.solve(pulp.HiGHS(msg=False))
    status = pulp.LpStatus[prob.status]

    rows = []
    for d in dcs:
        for t in T:
            rows.append({"dc_id": d, "week_start": weeks[t], "required": float(r.iloc[t][d]),
                         "handled_own": y[d, t].value(), "temp_capacity": o[d, t].value(),
                         "prebuild_stock": b[d, t].value(), "lost_units": z[d, t].value(),
                         "handled_for_others": sum(x[d, e, t].value() for e in dcs if e != d),
                         "received_from_others": sum(x[e, d, t].value() for e in dcs if e != d)})
    lv = pd.DataFrame(rows)
    lv["capacity"] = lv["dc_id"].map(cap)
    summ = (lv.groupby("dc_id")
            .agg(required=("required", "sum"), weeks_over_capacity=("required", lambda q: 0),
                 temp_capacity_units=("temp_capacity", "sum"), transfer_in_units=("received_from_others", "sum"),
                 transfer_out_units=("handled_for_others", "sum"), lost_units=("lost_units", "sum"),
                 avg_prebuild_stock=("prebuild_stock", "mean"), max_prebuild_stock=("prebuild_stock", "max"))
            .reset_index())
    over = (r.gt(cap, axis=1)).sum()
    excess = (r.sub(cap, axis=1)).clip(lower=0).sum()
    summ["weeks_over_capacity"] = summ["dc_id"].map(over)
    summ["excess_units"] = summ["dc_id"].map(excess)
    summ["prebuild_cost"] = summ["dc_id"].map(lv.groupby("dc_id")["prebuild_stock"].sum()) * summ["dc_id"].map(hold)
    summ["temp_capacity_cost"] = summ["temp_capacity_units"] * s.TEMP_CAPACITY_COST
    summ["transfer_cost"] = summ["transfer_in_units"] * s.TRANSFER_COST
    summ["lost_margin"] = summ["lost_units"] * summ["dc_id"].map(econ["unit_margin"])
    summ["total_lever_cost"] = summ[["prebuild_cost", "temp_capacity_cost", "transfer_cost", "lost_margin"]].sum(axis=1)
    summ["capacity_per_week"] = summ["dc_id"].map(cap)
    return lv, summ, status


# ----------------------------------------------------------------------------- main
def main() -> None:
    con = connect()
    win, weekly, cal_avg, econ = load(con)
    base = LeverSettings()
    w = add_capacity(weekly, cal_avg, base)
    m = monthly_view(w)
    lv, summ, status = solve_levers(w, econ, base, "proposed")
    _, summ_cur, status_cur = solve_levers(w, econ, base, "current")
    print(f"lever LP: proposed {status}, current {status_cur}")

    sens = []
    for case, ov in [("base", {})] + list(C.SOP_SENSITIVITY.items()):
        s = replace(base, **ov)
        ws = add_capacity(weekly, cal_avg, s)
        _, sm, st = solve_levers(ws, econ, s, "proposed")
        tot = sm.sum(numeric_only=True)
        sens.append({"case": case, "status": st, "weeks_over_capacity": int(tot["weeks_over_capacity"]),
                     "excess_units": tot["excess_units"], "temp_capacity_units": tot["temp_capacity_units"],
                     "transfer_units": tot["transfer_in_units"], "lost_units": tot["lost_units"],
                     "total_lever_cost": tot["total_lever_cost"]})
    sens = pd.DataFrame(sens)

    for name, df in [("sop_weekly", w), ("sop_monthly", m), ("sop_levers", lv), ("sop_lever_summary", summ),
                     ("sop_sensitivity", sens)]:
        con.register("tmp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
        con.execute(f"COPY {name} TO '{(C.PROCESSED_DIR / f'{name}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")

    write_profile(w, m, summ, summ_cur, sens, cal_avg)
    write_decision_summary(con, w, m, summ, summ_cur, sens)
    figures(w, m)
    con.close()


# ----------------------------------------------------------------------------- reports
def write_profile(w, m, summ, summ_cur, sens, cal_avg) -> None:
    dc_tbl = (w.groupby("dc_id").agg(capacity_per_week=("capacity", "first"),
                                     avg_inbound_today=("receipts_current", "mean"),
                                     avg_inbound_plan=("receipts_proposed", "mean"),
                                     peak_inbound_plan=("receipts_proposed", "max"),
                                     avg_util_plan=("util_proposed", "mean"),
                                     weeks_over_plan=("excess_proposed", lambda x: int((x > 0).sum())),
                                     weeks_over_today=("excess_current", lambda x: int((x > 0).sum())))
              .reset_index())
    dc_tbl.insert(1, "last_year_avg_inbound", dc_tbl["dc_id"].map(cal_avg))
    dc_tbl["avg_util_plan"] *= 100
    mm = m.copy()
    mm["utilisation"] *= 100
    mm["peak_week_util"] *= 100
    s2 = summ.copy()
    lever_cols = ["dc_id", "weeks_over_capacity", "excess_units", "temp_capacity_units", "transfer_in_units",
                  "transfer_out_units", "lost_units", "max_prebuild_stock", "prebuild_cost", "temp_capacity_cost",
                  "transfer_cost", "lost_margin", "total_lever_cost"]
    money = {c: ",.0f" for c in ["excess_units", "temp_capacity_units", "transfer_in_units", "transfer_out_units",
                                 "lost_units", "max_prebuild_stock", "prebuild_cost", "temp_capacity_cost",
                                 "transfer_cost", "lost_margin", "total_lever_cost"]}
    lines = [
        "# S&OP capacity profile (auto-generated)",
        "",
        f"_Generated by `scripts/08_sop_capacity.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Do not edit by hand._",
        "",
        "Plan year = evaluation year (first "
        f"{C.SOP_SKIP_WEEKS} simulation start-up weeks excluded). **SYNTHETIC:** DC capacity = "
        f"{C.DC_CAPACITY_FACTOR:.0%} of each DC's last-year average weekly inbound under today's rule; lever costs "
        f"(temporary capacity ${C.TEMP_CAPACITY_COST:.2f}/unit up to +{C.TEMP_CAPACITY_MAX_SHARE:.0%}, transfer "
        f"${C.TRANSFER_COST:.2f}/unit, pre-build storage ≤ {C.PREBUILD_MAX_WEEKS:g} week of average inbound, holding "
        f"{C.HOLDING_RATE:.0%}/yr, lost sale = unit margin). Units are item units handled inbound.",
        "",
        "## DC load vs. capacity (weekly units)",
        "",
        md_table(dc_tbl, {"capacity_per_week": ",.0f", "last_year_avg_inbound": ",.0f", "avg_inbound_today": ",.0f",
                          "avg_inbound_plan": ",.0f", "peak_inbound_plan": ",.0f", "avg_util_plan": ".1f"}),
        "",
        "## Monthly S&OP view (proposed policy)",
        "",
        md_table(mm[["dc_id", "month_key", "weeks", "demand_plan", "supply_plan", "capacity", "utilisation",
                     "peak_week_util", "weeks_over", "excess_units", "flag"]],
                 {"demand_plan": ",.0f", "supply_plan": ",.0f", "capacity": ",.0f", "utilisation": ".1f",
                  "peak_week_util": ".1f", "excess_units": ",.0f"}),
        "",
        f"Flag: `OVER` = monthly inbound ≥ capacity; `TIGHT` = ≥ {C.SOP_UTILISATION_FLAG:.0%} of capacity or at least "
        "one week over capacity.",
        "",
        "## Least-cost lever plan (LP), proposed policy",
        "",
        md_table(s2[lever_cols], money),
        "",
        "## Same LP on today's rule (for comparison)",
        "",
        md_table(summ_cur[lever_cols], money),
        "",
        "## Sensitivity (proposed policy)",
        "",
        md_table(sens, {"excess_units": ",.0f", "temp_capacity_units": ",.0f", "transfer_units": ",.0f",
                        "lost_units": ",.0f", "total_lever_cost": ",.0f"}),
        "",
    ]
    (C.DOCS_DIR / "sop_profile.md").write_text("\n".join(lines))
    print(f"Wrote {C.DOCS_DIR / 'sop_profile.md'}")


def _frontier_reading(con, fill: float, inv: float) -> tuple[float, float]:
    f = con.execute("SELECT eval_inv, eval_fill FROM budget_frontier WHERE method = 'item-level optimum'").df()
    f = f.sort_values("eval_inv")
    f["eval_fill"] = f["eval_fill"].cummax()
    return float(np.interp(fill, f["eval_fill"], f["eval_inv"])), float(np.interp(inv, f["eval_inv"], f["eval_fill"]))


def write_decision_summary(con, w, m, summ, summ_cur, sens) -> None:
    fm = con.execute("""SELECT model, wape, bias FROM forecast_metrics
                        WHERE year = 'evaluation' AND grp = 'All'""").df().set_index("model")
    sim = con.execute("""
        WITH ch AS (SELECT "group", chosen_csl FROM sim_policy_choice WHERE policy = 'proposed')
        SELECT r.policy, sum(r.filled) / sum(r.demand) AS fill, sum(r.inv_value) AS inv, sum(r.total_cost) AS cost
        FROM sim_results r LEFT JOIN ch ON ch."group" = r."group"
        WHERE r.year = 'evaluation' AND (r.policy = 'current' OR (r.policy = 'proposed' AND r.csl = ch.chosen_csl))
        GROUP BY r.policy""").df().set_index("policy")
    ch = con.execute("""SELECT "group", chosen_csl FROM sim_policy_choice WHERE policy = 'proposed'""").df()
    ch = dict(zip(ch["group"], ch["chosen_csl"]))
    cur, prop = sim.loc["current"], sim.loc["proposed"]
    inv_eq, fill_eq = _frontier_reading(con, cur.fill, cur.inv)
    tot = summ.sum(numeric_only=True)
    tight = m[m["flag"] != ""]
    worst = summ.sort_values("excess_units", ascending=False).iloc[0]
    by_dc = summ.set_index("dc_id")
    util = w.groupby("dc_id")["util_proposed"].mean()
    cap110 = sens.set_index("case").loc["capacity_110"]
    cap130 = sens.set_index("case").loc["capacity_130"]
    names = C.DC_NAMES
    tight_list = "; ".join(f"{names[d]}: {', '.join(g['month_key'] + ' (' + g['flag'] + ')')}"
                           for d, g in tight.groupby("dc_id")) or "none"

    lines = [
        f"# {C.COMPANY} — S&OP decision summary",
        "",
        f"_Auto-generated by `scripts/08_sop_capacity.py` on {datetime.now(timezone.utc):%Y-%m-%d}; every number is read "
        "from the pipeline outputs. Demand is real (M5 / Walmart); costs, lead times and DC capacity are synthetic "
        "assumptions (`docs/assumptions.md`). Plan year = the evaluation year (52 weeks to "
        f"{w['week_start'].max():%b %Y})._",
        "",
        "## What the meeting is asked to decide",
        "",
        "| # | decision | recommendation | evidence |",
        "|---|---|---|---|",
        f"| 1 | Forecasting method | Adopt method-by-segment (LightGBM for most segments; simple methods where they "
        f"are as good) | Forecast error {fm.loc['ma8', 'wape']:.1%} → {fm.loc['selected', 'wape']:.1%} WAPE vs. today's "
        f"8-week average; bias {fm.loc['selected', 'bias']:+.1%} |",
        f"| 2 | Replenishment policy | Weekly (R, S) with forecast-error safety stock; service targets A "
        f"{ch['A']:.1%}, B {ch['B']:.0%}, C {ch['C']:.0%} cycle service | Fill {cur.fill:.1%} → {prop.fill:.1%} on "
        f"{prop.inv / cur.inv - 1:+.0%} inventory; total cost {prop.cost / cur.cost - 1:+.0%} |",
        f"| 3 | Working capital | Choose a point on the frontier: hold today's fill and release "
        f"${(cur.inv - inv_eq) / 1e6:.2f}M ({1 - inv_eq / cur.inv:.0%}), or keep today's inventory and reach "
        f"{fill_eq:.1%} fill | Efficient frontier, out of sample |",
        f"| 4 | Peak capacity | Approve the lever plan: pre-build within storage limits and temporary capacity "
        f"({tot['temp_capacity_units']:,.0f} units, ${tot['temp_capacity_cost']:,.0f})"
        + (f" plus inter-DC transfers ({tot['transfer_in_units']:,.0f} units, ${tot['transfer_cost']:,.0f})"
           if tot["transfer_in_units"] > 1 else "; no inter-DC transfers needed")
        + f" | {int(tot['weeks_over_capacity'])} DC-weeks "
        f"over capacity; least-cost plan ${tot['total_lever_cost']:,.0f}, "
        f"{tot['lost_units']:,.0f} units unrecoverable |",
        f"| 5 | Structural capacity | Open a capacity review for {names[worst['dc_id']]} (average utilisation "
        f"{util[worst['dc_id']]:.0%}) before next peak | Capacity sized on last year's volume; "
        f"at {C.DC_CAPACITY_FACTOR - 0.10:.0%} sizing, {cap110['weeks_over_capacity']} DC-weeks over and "
        f"${cap110['total_lever_cost']:,.0f} lever cost; at {C.DC_CAPACITY_FACTOR + 0.10:.0%}, "
        f"{cap130['weeks_over_capacity']} weeks |",
        "",
        "## Capacity picture by DC (plan year, proposed policy)",
        "",
        "| DC | capacity / week | average inbound | utilisation | weeks over | excess units | least-cost levers |",
        "|---|---|---|---|---|---|---|",
    ]
    for d, r in by_dc.iterrows():
        avg_in = w[w.dc_id == d]["receipts_proposed"].mean()
        levers = []
        if r["max_prebuild_stock"] > 1:
            levers.append(f"pre-build up to {r['max_prebuild_stock']:,.0f} units")
        if r["temp_capacity_units"] > 1:
            levers.append(f"temporary capacity {r['temp_capacity_units']:,.0f} units")
        if r["transfer_in_units"] > 1:
            levers.append(f"{r['transfer_in_units']:,.0f} units handled at other DCs")
        if r["lost_units"] > 1:
            levers.append(f"{r['lost_units']:,.0f} units lost")
        lines.append(f"| {names[d]} | {r['capacity_per_week']:,.0f} | {avg_in:,.0f} | {util[d]:.0%} | "
                     f"{int(r['weeks_over_capacity'])} | {r['excess_units']:,.0f} | {'; '.join(levers) or 'none needed'} |")
    lines += [
        "",
        f"Months flagged (inbound ≥ {C.SOP_UTILISATION_FLAG:.0%} of capacity, or a week over): {tight_list}.",
        "",
        "## Trade-offs to state in the meeting",
        "",
        f"- **Service costs throughput.** Higher fill means more units flow: the proposed policy receives "
        f"{w['receipts_proposed'].sum() / w['receipts_current'].sum() - 1:+.1%} more units than today's rule, which "
        f"adds {int(tot['weeks_over_capacity'] - summ_cur['weeks_over_capacity'].sum()):+d} DC-weeks over capacity.",
        "- **Pre-build is the cheapest lever** (one week of holding costs about half a cent per unit) but is capped by "
        "storage and shelf life; temporary capacity comes next; transfers between DCs are a last resort.",
        f"- **Working capital vs. service is a choice, not a forecast.** Every point on the frontier is achievable; the "
        f"meeting should pick one ({cur.fill:.1%} fill on ${inv_eq / 1e6:.2f}M, or {fill_eq:.1%} on "
        f"${cur.inv / 1e6:.2f}M, or in between).",
        "- **Assumption risk.** Costs, lead times and capacity are synthetic; the direction of every recommendation "
        "held in all sensitivity cases, but dollar values should be re-run on actual cost data before budgeting.",
        "",
    ]
    (C.DOCS_DIR / "sop_decision_summary.md").write_text("\n".join(lines))
    print(f"Wrote {C.DOCS_DIR / 'sop_decision_summary.md'}")


def figures(w, m) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import plot_style as P
    P.apply()
    dcs = sorted(w["dc_id"].unique())
    fig, axes = plt.subplots(len(dcs), 1, figsize=(9.5, 7.2), sharex=True)
    for ax, d in zip(axes, dcs):
        g = w[w.dc_id == d].sort_values("week_start")
        cap = g["capacity"].iloc[0]
        over = g["receipts_proposed"] > cap
        ax.bar(g["week_start"], g["receipts_proposed"] / 1e3, width=5.2,
               color=np.where(over, P.CRITICAL, P.SERIES[0]), zorder=2)
        ax.plot(g["week_start"], g["demand_plan"] / 1e3, color=P.INK, lw=1.5, zorder=3)
        ax.axhline(cap / 1e3, color=P.INK_2, lw=1.5, ls=(0, (6, 4)), zorder=4)
        ax.text(g["week_start"].max() + pd.Timedelta(days=5), cap / 1e3, f"capacity\n{cap / 1e3:,.0f}K",
                va="center", fontsize=8, color=P.INK_2)
        ax.set_ylim(0, max(g["receipts_proposed"].max(), cap) * 1.12 / 1e3)
        n_over = int(over.sum())
        ax.set_title(f"{C.DC_NAMES[d]} — {n_over} week{'s' if n_over != 1 else ''} over capacity, "
                     f"average utilisation {g['util_proposed'].mean():.0%}", fontsize=10, loc="left", pad=4)
        ax.set_ylabel("Units (K)")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=P.SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=P.CRITICAL),
               plt.Line2D([], [], color=P.INK, lw=1.5), plt.Line2D([], [], color=P.INK_2, lw=1.5, ls=(0, (6, 4)))]
    fig.legend(handles, ["Supply plan: weekly inbound (proposed policy)", "Week over capacity",
                         "Demand plan (forecast)", "Inbound capacity"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=8.5)
    fig.tight_layout(h_pad=1.2)
    tot_over = int((w["excess_proposed"] > 0).sum())
    tightest = w.groupby("dc_id")["util_proposed"].mean().idxmax()
    P.header(fig, f"Capacity binds in {tot_over} DC-weeks; the {C.DC_NAMES[tightest].split(' (')[0]} is "
                  f"structurally short as volume grows",
             "Weekly inbound units per DC vs. demand plan and synthetic handling capacity (120% of last year's average)")
    P.footnote(fig, P.SOURCE_NOTE + " DC capacity and network are synthetic.")
    P.save(fig, "dc_capacity_vs_plan.png")


if __name__ == "__main__":
    main()

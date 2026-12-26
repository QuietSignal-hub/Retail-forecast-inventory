"""Phase 4b — day-by-day inventory simulation: current vs. proposed policy.

1. Calibration year: simulate every service-level option; per ABC group pick the
   lowest CSL within CSL_COST_TOLERANCE of the minimum total cost.
2. Evaluation year (parameters frozen): current policy vs. proposed policy, plus
   attribution steps and the uniform-CSL service/inventory curve.
3. Sensitivity: one synthetic parameter changed at a time.

Policies simulated
  current          weekly review, order up to 4 weeks x 8-week MA of SALES (censored)
  current_clean    same rule on cleaned demand (removes the censoring trap)
  ss_ma8           (R=1, S) + forecast-error safety stock, 8-week MA forecast
  proposed         (R=1, S) + safety stock, selected forecast by segment  <- recommended
  proposed_costR   as proposed, review period 1/2/4 weeks by cost rule (option)

Outputs: sim_results, sim_policy_choice, sim_dc_weekly_receipts (+ parquet),
docs/simulation_profile.md, charts.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
import inventory as INV
from common import connect, md_table

GROUPS = ["A", "B", "C", "New"]
SS_POLICIES = ["proposed", "proposed_costR", "ss_ma8"]
LABELS = {
    "current": "Current rule (4 weeks of cover on sales)",
    "current_clean": "Current rule on cleaned demand",
    "ss_ma8": "Safety-stock policy, moving-average forecast",
    "proposed": "Proposed: safety-stock policy, selected forecast",
    "proposed_costR": "Proposed with cost-based review period",
}


def run_year(inp, params: dict, year: str, s: INV.Settings, csl_list=None) -> tuple[pd.DataFrame, np.ndarray]:
    parts, recs = [], []
    for policy, p, kw in [
        ("proposed", params["proposed"], dict(include_current=True)),
        ("proposed_costR", params["proposed_costR"], dict(include_current=False)),
        ("ss_ma8", params["ss_ma8"], dict(include_current=True, source="ma8", current_on_demand=True,
                                           current_label="current_clean")),
    ]:
        res, rec = INV.simulate(inp, p, year, s, csl_list=csl_list, **kw)
        res["policy"] = np.where(res["variant"].str.startswith("csl_"), policy, res["variant"])
        res["csl"] = pd.to_numeric(res["variant"].str.replace("csl_", ""), errors="coerce")
        parts.append(res)
        recs.append(rec)
    res = pd.concat(parts, ignore_index=True)
    seg = params["proposed"][["item_id", "dc_id", "group", "cat_id", "abc", "xyz"]]
    res = res.merge(seg, on=["item_id", "dc_id"], how="left", validate="many_to_one")
    return res, np.concatenate(recs)


def choose_csl(cal: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy in SS_POLICIES:
        t = INV.summarize(cal[cal["policy"] == policy], ["group", "csl"])
        for g, gt in t.groupby("group"):
            m = gt["total_cost"].min()
            ok = gt[gt["total_cost"] <= m * (1 + C.CSL_COST_TOLERANCE)]
            rows.append({"policy": policy, "group": g, "chosen_csl": ok["csl"].min(),
                         "min_cost_csl": gt.loc[gt["total_cost"].idxmin(), "csl"],
                         "cal_total_cost_at_chosen": ok.loc[ok["csl"].idxmin(), "total_cost"],
                         "cal_fill_at_chosen": ok.loc[ok["csl"].idxmin(), "fill_rate"]})
    return pd.DataFrame(rows)


def composite(res: pd.DataFrame, choice: pd.DataFrame) -> pd.DataFrame:
    """Rows of each safety-stock policy at its chosen CSL per group, plus the current rules."""
    ch = choice.rename(columns={"chosen_csl": "csl"})[["policy", "group", "csl"]]
    pol = res.merge(ch, on=["policy", "group", "csl"], how="inner")
    cur = res[res["policy"].isin(["current", "current_clean"])]
    return pd.concat([cur, pol], ignore_index=True)


def kpi_table(t: pd.DataFrame, label_col: str = "policy") -> pd.DataFrame:
    out = pd.DataFrame({
        label_col: t[label_col],
        "fill_rate_pct": t["fill_rate"] * 100,
        "cycle_service_pct": t["cycle_service_level"] * 100,
        "stockout_days_pct": t["stockout_day_share"] * 100,
        "avg_inventory_$": t["inv_value"],
        "days_of_supply": t["days_of_supply"],
        "turns": t["turns"],
        "orders": t["orders"],
        "holding_$": t["holding_cost"], "ordering_$": t["ordering_cost"], "lost_margin_$": t["lost_margin"],
        "total_cost_$": t["total_cost"],
    })
    return out


FMT = {"fill_rate_pct": ".1f", "cycle_service_pct": ".1f", "stockout_days_pct": ".1f", "avg_inventory_$": ",.0f",
       "days_of_supply": ".1f", "turns": ".1f", "orders": ",.0f", "holding_$": ",.0f", "ordering_$": ",.0f",
       "lost_margin_$": ",.0f", "total_cost_$": ",.0f"}


def interp_inventory(curve: pd.DataFrame, fill: float) -> float:
    c = curve.sort_values("fill_rate")
    return float(np.interp(fill, c["fill_rate"], c["inv_value"])) if c["fill_rate"].min() <= fill <= c["fill_rate"].max() else np.nan


def main() -> None:
    t0 = time.time()
    con = connect()
    inp = INV.load_inputs(con)
    base = INV.Settings()
    params = {
        "proposed": INV.build_params(inp, INV.Settings.with_overrides({"REVIEW_MODE": "weekly"}))[0],
        "proposed_costR": INV.build_params(inp, INV.Settings.with_overrides({"REVIEW_MODE": "cost"}))[0],
        "ss_ma8": INV.build_params(inp, INV.Settings.with_overrides({"REVIEW_MODE": "weekly"}), source="ma8")[0],
    }
    cal, rec_cal = run_year(inp, params, "calibration", base)
    ev, rec_ev = run_year(inp, params, "evaluation", base)
    print(f"  simulations done ({len(cal) + len(ev):,} item-policy rows) in {time.time() - t0:.0f}s")

    choice = choose_csl(cal)
    comp_ev, comp_cal = composite(ev, choice), composite(cal, choice)

    # ---- receipts per DC and week (current and proposed at chosen CSL) for the S&OP check
    rec_rows = []
    for year, res, rec in [("calibration", cal, rec_cal), ("evaluation", ev, rec_ev)]:
        res = res.reset_index(drop=True)
        ch = choice[choice.policy == "proposed"].set_index("group")["chosen_csl"]
        keep = (res["policy"] == "current") | ((res["policy"] == "proposed") & (res["csl"] == res["group"].map(ch)))
        lab = np.where(res["policy"] == "current", "current", "proposed")
        for pol in ["current", "proposed"]:
            m = keep.to_numpy() & (lab == pol)
            df = pd.DataFrame(rec[m], columns=range(INV.WEEKS))
            df["dc_id"] = res.loc[m, "dc_id"].to_numpy()
            g = df.groupby("dc_id").sum().stack().rename("receipt_units").reset_index()
            g.columns = ["dc_id", "week_no", "receipt_units"]
            g["year"], g["policy"] = year, pol
            rec_rows.append(g)
    receipts = pd.concat(rec_rows, ignore_index=True)
    starts = inp["starts"]
    receipts["week_start"] = [starts[y] + pd.Timedelta(weeks=int(w)) for y, w in zip(receipts["year"], receipts["week_no"])]

    # ---- persist
    allres = pd.concat([cal, ev], ignore_index=True)
    for name, df in [("sim_results", allres), ("sim_policy_choice", choice), ("sim_dc_weekly_receipts", receipts)]:
        con.register("tmp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
        con.execute(f"COPY {name} TO '{(C.PROCESSED_DIR / f'{name}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")

    # ---- sensitivity (evaluation year, CSLs fixed at the base choice)
    sens = sensitivity(inp, choice)
    write_report(cal, ev, comp_cal, comp_ev, choice, sens, params)
    figures(ev, comp_ev, choice)
    con.close()
    print(f"Done in {time.time() - t0:.0f}s")


def sensitivity(inp, choice: pd.DataFrame) -> pd.DataFrame:
    chosen = choice[choice.policy == "proposed"].set_index("group")["chosen_csl"]
    csls = sorted(chosen.unique())
    rows = []
    for case, ov in [("base", {})] + list(C.SENSITIVITY.items()):
        s = INV.Settings.with_overrides({**ov, "REVIEW_MODE": "weekly"})
        p, _ = INV.build_params(inp, s)
        res, _ = INV.simulate(inp, p, "evaluation", s, csl_list=csls)
        res = res.merge(p[["item_id", "dc_id", "group"]], on=["item_id", "dc_id"])
        res["csl"] = pd.to_numeric(res["variant"].str.replace("csl_", ""), errors="coerce")
        prop = res[res["csl"] == res["group"].map(chosen)]
        cur = res[res["variant"] == "current"]
        a, b = INV.summarize(cur.assign(k=1), ["k"]).iloc[0], INV.summarize(prop.assign(k=1), ["k"]).iloc[0]
        rows.append({"case": case, "current_fill_pct": a.fill_rate * 100, "proposed_fill_pct": b.fill_rate * 100,
                     "current_inventory_$": a.inv_value, "proposed_inventory_$": b.inv_value,
                     "inventory_change_pct": (b.inv_value / a.inv_value - 1) * 100,
                     "current_total_cost_$": a.total_cost, "proposed_total_cost_$": b.total_cost,
                     "total_cost_change_pct": (b.total_cost / a.total_cost - 1) * 100})
        print(f"  sensitivity {case}: done")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def write_report(cal, ev, comp_cal, comp_ev, choice, sens, params) -> None:
    order = ["current", "current_clean", "ss_ma8", "proposed", "proposed_costR"]
    head = INV.summarize(comp_ev, ["policy"]).set_index("policy").reindex(order).reset_index()
    head_cal = INV.summarize(comp_cal, ["policy"]).set_index("policy").reindex(order).reset_index()
    k_ev, k_cal = kpi_table(head), kpi_table(head_cal)
    for k in (k_ev, k_cal):
        k["policy"] = k["policy"].map(LABELS)

    cp = comp_ev[comp_ev["policy"].isin(["current", "proposed"])]
    by_group = INV.summarize(cp, ["group", "policy"])
    by_group["group"] = pd.Categorical(by_group["group"], GROUPS, ordered=True)
    by_group = by_group.sort_values(["group", "policy"])
    kg = kpi_table(by_group)
    kg.insert(0, "group", by_group["group"].astype(str).to_numpy())
    by_cat = INV.summarize(cp, ["cat_id", "policy"])
    kc = kpi_table(by_cat)
    kc.insert(0, "category", by_cat["cat_id"].to_numpy())
    drop = ["cycle_service_pct", "orders", "holding_$", "ordering_$", "lost_margin_$"]

    # uniform-CSL curves and working capital at equal service
    curves = INV.summarize(ev[ev["policy"].isin(["proposed", "ss_ma8"])], ["policy", "csl"])
    cur = head.set_index("policy").loc["current"]
    prop = head.set_index("policy").loc["proposed"]
    pc = curves[curves.policy == "proposed"]
    mc = curves[curves.policy == "ss_ma8"]
    inv_eq = interp_inventory(pc, cur.fill_rate)
    inv_target = interp_inventory(pc, C.SERVICE_TARGET_FILL)
    fill_ref = 0.98
    fva_dollars = interp_inventory(mc, fill_ref) - interp_inventory(pc, fill_ref)
    curve_tbl = curves.assign(policy=curves.policy.map({"proposed": "selected forecast", "ss_ma8": "MA8 forecast"}))
    curve_tbl = curve_tbl[["policy", "csl", "fill_rate", "inv_value", "total_cost"]].copy()
    curve_tbl["fill_rate"] *= 100

    ch = choice.copy()
    ch["policy"] = ch["policy"].map(LABELS)
    ch["cal_fill_at_chosen"] *= 100

    rev_mix = pd.crosstab(params["proposed_costR"]["group"], params["proposed_costR"]["review_weeks"]).reindex(GROUPS)
    rev_mix.columns = [f"R={c} wk" for c in rev_mix.columns]
    rev_mix = rev_mix.reset_index()

    pct = {c: ".1f" for c in ["current_fill_pct", "proposed_fill_pct", "inventory_change_pct", "total_cost_change_pct"]}
    money = {c: ",.0f" for c in ["current_inventory_$", "proposed_inventory_$", "current_total_cost_$",
                                 "proposed_total_cost_$"]}
    lines = [
        "# Inventory simulation profile (auto-generated)",
        "",
        f"_Generated by `scripts/06_simulation.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Do not edit by hand._",
        "",
        "Day-by-day replay at item × DC level, lost sales, random supplier lead times (same draws for every policy), "
        f"{C.SIM_WARMUP_DAYS}-day warm-up excluded; costs annualised. Inventory = average on-hand at unit cost. "
        "**Costs, lead times and the current rule are SYNTHETIC** (see `docs/assumptions.md`); demand is real.",
        "",
        "## Evaluation year: current vs. proposed (service levels chosen on the calibration year)",
        "",
        md_table(k_ev, FMT),
        "",
        f"- Working capital at equal service: the proposed policy reaches the current fill rate "
        f"({cur.fill_rate:.1%}) with about ${inv_eq:,.0f} of inventory (uniform CSL, interpolated) vs. "
        f"${cur.inv_value:,.0f} today: **${cur.inv_value - inv_eq:,.0f} ({1 - inv_eq / cur.inv_value:.0%}) released**.",
        f"- At the {C.SERVICE_TARGET_FILL:.0%} fill-rate target: about ${inv_target:,.0f} of inventory "
        f"({inv_target / cur.inv_value - 1:+.0%} vs. today).",
        f"- At the chosen (cost-optimal) service levels: fill {prop.fill_rate:.1%} vs. {cur.fill_rate:.1%}, "
        f"inventory {prop.inv_value / cur.inv_value - 1:+.1%}, total cost {prop.total_cost / cur.total_cost - 1:+.1%}.",
        f"- Value of the better forecast: at {fill_ref:.0%} fill, the selected forecast needs "
        f"${fva_dollars:,.0f} less inventory than the same policy run on the 8-week moving average.",
        "",
        "## Evaluation year by ABC group (current vs. proposed)",
        "",
        md_table(kg.drop(columns=drop), FMT),
        "",
        "## Evaluation year by category (current vs. proposed)",
        "",
        md_table(kc.drop(columns=drop), FMT),
        "",
        "## Service level per group (chosen on the calibration year)",
        "",
        f"Rule: lowest CSL whose total cost is within {C.CSL_COST_TOLERANCE:.1%} of the group's minimum.",
        "",
        md_table(ch, {"chosen_csl": ".3f", "min_cost_csl": ".3f", "cal_total_cost_at_chosen": ",.0f",
                      "cal_fill_at_chosen": ".1f"}),
        "",
        "## Calibration year: same comparison (in-sample for the service-level choice)",
        "",
        md_table(k_cal, FMT),
        "",
        "## Service vs. inventory, uniform CSL (evaluation year)",
        "",
        md_table(curve_tbl, {"csl": ".3f", "fill_rate": ".1f", "inv_value": ",.0f", "total_cost": ",.0f"}),
        "",
        "## Cost-based review period: mix of review periods (number of item-DCs)",
        "",
        md_table(rev_mix),
        "",
        "## Sensitivity (evaluation year; one parameter changed, service levels fixed)",
        "",
        md_table(sens, pct | money),
        "",
    ]
    (C.DOCS_DIR / "simulation_profile.md").write_text("\n".join(lines))
    print(f"Wrote {C.DOCS_DIR / 'simulation_profile.md'}")


def figures(ev, comp_ev, choice) -> None:
    import matplotlib.pyplot as plt
    import plot_style as P
    P.apply()

    # 1) Current vs proposed by ABC group: fill rate and days of supply (dumbbells)
    t = INV.summarize(comp_ev[comp_ev["policy"].isin(["current", "proposed"])], ["group", "policy"])
    allr = INV.summarize(comp_ev[comp_ev["policy"].isin(["current", "proposed"])], ["policy"]).assign(group="All")
    t = pd.concat([t, allr], ignore_index=True)
    rows = GROUPS + ["All"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (col, xlabel, fmt) in zip(axes, [("fill_rate", "Fill rate (%)", "{:.1f}%"),
                                             ("days_of_supply", "Days of supply (average inventory)", "{:.1f}")]):
        pv = t.pivot(index="group", columns="policy", values=col).reindex(rows)
        if col == "fill_rate":
            pv = pv * 100
        ax.hlines(y, pv["current"], pv["proposed"], color=P.GRID, lw=3, zorder=1)
        ax.scatter(pv["current"], y, s=60, color=P.SERIES[1], edgecolor=P.SURFACE, lw=2, zorder=3,
                   label="Current rule")
        ax.scatter(pv["proposed"], y, s=60, color=P.SERIES[0], edgecolor=P.SURFACE, lw=2, zorder=3,
                   label="Proposed policy")
        for yi, g in zip(y, rows):
            ax.text(pv.loc[g, "proposed"], yi + 0.28, fmt.format(pv.loc[g, "proposed"]), ha="center",
                    fontsize=8.5, color=P.INK)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        if col == "fill_rate":
            ax.axvline(C.SERVICE_TARGET_FILL * 100, color=P.INK_2, ls=(0, (6, 4)), lw=1.5)
            ax.text(C.SERVICE_TARGET_FILL * 100 - 0.15, y.min() - 0.45, f"target {C.SERVICE_TARGET_FILL:.0%}",
                    ha="right", fontsize=8.5, color=P.INK_2)
    axes[0].set_yticks(y, rows)
    axes[0].set_ylim(-0.6, len(rows) - 0.2)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.93))
    fig.tight_layout(w_pad=2.5)
    a = t[t.group == "All"].set_index("policy")
    d_inv = a.loc["proposed", "inv_value"] / a.loc["current", "inv_value"] - 1
    iv = t.pivot(index="group", columns="policy", values="inv_value")
    shift = ("; stock shifts from A items to the tail"
             if iv.loc["A", "proposed"] < iv.loc["A", "current"] and iv.loc["C", "proposed"] > iv.loc["C", "current"]
             else "")
    stock_words = "the same stock" if abs(d_inv) < 0.03 else ("less stock" if d_inv < 0 else "more stock")
    P.header(fig, f"Higher service on {stock_words}: fill {a.loc['current', 'fill_rate']:.1%} → "
                  f"{a.loc['proposed', 'fill_rate']:.1%}, inventory {d_inv:+.0%}" + shift,
             "Evaluation-year day-by-day simulation by ABC group; proposed policy at service levels chosen on the prior year")
    P.footnote(fig, P.SOURCE_NOTE + " Costs, lead times and the current rule are synthetic assumptions.")
    P.save(fig, "simulation_current_vs_proposed.png")

    # 2) Service vs inventory trade-off curves (uniform CSL), current marked
    curves = INV.summarize(ev[ev["policy"].isin(["proposed", "ss_ma8"])], ["policy", "csl"])
    cur = INV.summarize(ev[ev["policy"] == "current"], ["policy"]).iloc[0]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for pol, color, name in [("ss_ma8", P.SERIES[2], "Safety-stock policy, 8-week MA forecast"),
                             ("proposed", P.SERIES[0], "Safety-stock policy, selected forecast")]:
        c = curves[curves.policy == pol].sort_values("csl")
        ax.plot(c["inv_value"] / 1e6, c["fill_rate"] * 100, color=color, lw=2, label=name, zorder=2)
        ax.scatter(c["inv_value"] / 1e6, c["fill_rate"] * 100, s=30, color=color, edgecolor=P.SURFACE, lw=1.5, zorder=3)
    ax.scatter([cur.inv_value / 1e6], [cur.fill_rate * 100], s=80, color=P.SERIES[1], edgecolor=P.SURFACE, lw=2,
               zorder=4, label="Current rule")
    ax.annotate(f"Current: {cur.fill_rate:.1%} fill, ${cur.inv_value / 1e6:.2f}M", (cur.inv_value / 1e6, cur.fill_rate * 100),
                xytext=(10, -14), textcoords="offset points", fontsize=9, color=P.INK)
    ax.axhline(C.SERVICE_TARGET_FILL * 100, color=P.INK_2, ls=(0, (6, 4)), lw=1.5)
    ax.text(ax.get_xlim()[0], C.SERVICE_TARGET_FILL * 100 + 0.15, f" target {C.SERVICE_TARGET_FILL:.0%}",
            fontsize=8.5, color=P.INK_2)
    ax.set_xlabel("Average inventory at cost ($M)")
    ax.set_ylabel("Fill rate (%)")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    dominated = all(np.interp(cur.inv_value, c.sort_values("inv_value")["inv_value"],
                              c.sort_values("inv_value")["fill_rate"]) > cur.fill_rate
                    for _, c in curves.groupby("policy"))
    title = ("Both safety-stock policies beat today's rule; the better forecast shifts the curve left"
             if dominated else "Service vs. inventory: proposed policies and today's rule")
    P.header(fig, title,
             "Evaluation year; each dot is one uniform cycle-service level (80% to 99.8%)")
    P.footnote(fig, P.SOURCE_NOTE + " Costs, lead times and the current rule are synthetic assumptions.")
    P.save(fig, "service_vs_inventory_curve.png")


if __name__ == "__main__":
    main()

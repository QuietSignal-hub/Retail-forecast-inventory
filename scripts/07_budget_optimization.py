"""Phase 5 — inventory budget allocation and the service / inventory efficient frontier.

Multiple-choice knapsack solved with PuLP (HiGHS solver):
    x[i,k] = 1 if item-DC i gets cycle-service option k
    max  sum filled[i,k] x[i,k]            s.t. sum inv[i,k] x[i,k] <= budget,  sum_k x[i,k] = 1
    min  sum inv[i,k] x[i,k]               s.t. sum filled[i,k] x[i,k] >= fill_target * demand
Options (inventory, units filled) per item and service level come from the Phase 4
day-by-day simulation of the proposed policy. Allocations are chosen on the
calibration year and scored on the evaluation year (out of sample).

Two granularities: per item-DC (upper bound) and per segment (implementable table).
Outputs: budget_frontier, budget_scenarios, budget_allocation_segment,
budget_allocation_item (+ parquet), docs/optimization_profile.md, efficient_frontier.png.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pulp

import config as C
from common import connect, md_table

GROUP_ORDER = ["AX", "AY", "AZ", "BX", "BY", "BZ", "CX", "CY", "CZ", "Intermittent/lumpy", "New"]


# ----------------------------------------------------------------------------- data
def load(con):
    seg = con.execute("SELECT item_id, dc_id, cat_id, abc, xyz, sb_class, status FROM segments").df()
    g = seg["abc"].fillna("") + seg["xyz"].fillna("")
    g = g.where(~seg["sb_class"].isin(["intermittent", "lumpy"]), "Intermittent/lumpy")
    seg["segment"] = g.where(seg["status"] == "segmented", "New")
    res = con.execute("""
        SELECT item_id, dc_id, year, csl, demand, filled, inv_value, total_cost, lost_margin, holding_cost
        FROM sim_results WHERE policy = 'proposed'""").df()
    cur = con.execute("""
        SELECT year, sum(filled) / sum(demand) AS fill, sum(inv_value) AS inv, sum(total_cost) AS cost
        FROM sim_results WHERE policy = 'current' GROUP BY year""").df().set_index("year")
    choice = con.execute("SELECT * FROM sim_policy_choice WHERE policy = 'proposed'").df()
    csl = sorted(res["csl"].unique())
    keys = seg.sort_values(["dc_id", "item_id"]).reset_index(drop=True)
    idx = pd.MultiIndex.from_frame(keys[["item_id", "dc_id"]])
    arr = {}
    for year in ["calibration", "evaluation"]:
        r = res[res["year"] == year]
        for col in ["filled", "inv_value", "demand"]:
            arr[(year, col)] = (r.pivot_table(index=["item_id", "dc_id"], columns="csl", values=col)
                                .reindex(index=idx, columns=csl).to_numpy())
    return keys, arr, csl, cur, choice


# ----------------------------------------------------------------------------- MILP
def solve_mckp(inv: np.ndarray, fill: np.ndarray, mode: str, rhs: float) -> tuple[np.ndarray, str]:
    """Multiple-choice knapsack. mode 'max_fill': rhs = budget; 'min_inv': rhs = units to fill.
    Returns the chosen option index per row."""
    n, k = inv.shape
    prob = pulp.LpProblem("allocation", pulp.LpMaximize if mode == "max_fill" else pulp.LpMinimize)
    x = [[pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for j in range(k)] for i in range(n)]
    fill_expr = pulp.lpSum(fill[i, j] * x[i][j] for i in range(n) for j in range(k))
    inv_expr = pulp.lpSum(inv[i, j] * x[i][j] for i in range(n) for j in range(k))
    if mode == "max_fill":
        prob += fill_expr
        prob += inv_expr <= rhs, "budget"
    else:
        prob += inv_expr
        prob += fill_expr >= rhs, "service"
    for i in range(n):
        prob += pulp.lpSum(x[i]) == 1
    prob.solve(pulp.HiGHS(msg=False, gapRel=C.MIP_GAP, timeLimit=C.MIP_TIME_LIMIT))
    status = pulp.LpStatus[prob.status]
    choice = np.array([int(np.argmax([v.varValue or 0 for v in row])) for row in x])
    return choice, status


class Allocator:
    """Wraps item- and segment-level models; handles items fixed outside the optimisation."""

    def __init__(self, keys, arr, csl, choice):
        self.keys, self.arr, self.csl = keys, arr, csl
        cal_dem = arr[("calibration", "demand")][:, 0]
        self.free = cal_dem > 0
        new_csl = float(choice.set_index("group").loc["New", "chosen_csl"])
        self.k_fixed = csl.index(new_csl)
        self.segments = [g for g in GROUP_ORDER if g in set(keys["segment"])]
        self.seg_of = keys["segment"].to_numpy()

    def totals(self, choice_idx: np.ndarray, year: str) -> tuple[float, float, float]:
        rows = np.arange(len(choice_idx))
        inv = self.arr[(year, "inv_value")][rows, choice_idx].sum()
        filled = self.arr[(year, "filled")][rows, choice_idx].sum()
        dem = self.arr[(year, "demand")][:, 0].sum()
        return inv, filled / dem, filled

    def _full(self, choice_free: np.ndarray) -> np.ndarray:
        full = np.full(len(self.keys), self.k_fixed)
        full[self.free] = choice_free
        return full

    def fixed_totals(self):
        inv = self.arr[("calibration", "inv_value")][~self.free, self.k_fixed].sum()
        filled = self.arr[("calibration", "filled")][~self.free, self.k_fixed].sum()
        return inv, filled

    def solve(self, level: str, mode: str, target: float) -> tuple[np.ndarray, str]:
        """target: budget ($) for max_fill, fill rate for min_inv (network totals incl. fixed items)."""
        inv = self.arr[("calibration", "inv_value")][self.free]
        fill = self.arr[("calibration", "filled")][self.free]
        f_inv, f_fill = self.fixed_totals()
        dem = self.arr[("calibration", "demand")][:, 0].sum()
        rhs = target - f_inv if mode == "max_fill" else target * dem - f_fill
        if level == "item":
            ch, status = solve_mckp(inv, fill, mode, rhs)
            return self._full(ch), status
        seg = self.seg_of[self.free]
        G = np.vstack([inv[seg == g].sum(axis=0) for g in self.segments])
        F = np.vstack([fill[seg == g].sum(axis=0) for g in self.segments])
        ch_g, status = solve_mckp(G, F, mode, rhs)
        lookup = dict(zip(self.segments, ch_g))
        return self._full(np.array([lookup[g] for g in seg])), status


# ----------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    con = connect()
    keys, arr, csl, cur, choice = load(con)
    A = Allocator(keys, arr, csl, choice)
    print(f"{A.free.sum():,} item-DCs optimised, {(~A.free).sum():,} fixed at the New-item CSL")

    # uniform CSL and the Phase 4 proposed policy, for reference
    uniform = []
    for k, c in enumerate(csl):
        ch = np.full(len(keys), k)
        ci, cf, _ = A.totals(ch, "calibration")
        ei, ef, _ = A.totals(ch, "evaluation")
        uniform.append({"method": "uniform CSL", "csl": c, "cal_inv": ci, "cal_fill": cf, "eval_inv": ei, "eval_fill": ef})
    uniform = pd.DataFrame(uniform)
    grp_csl = choice.set_index("group")["chosen_csl"]
    abc = keys["abc"].fillna("New")
    prop_choice = np.array([csl.index(grp_csl[g]) for g in abc])
    prop = dict(zip(["cal_inv", "cal_fill", "_"], A.totals(prop_choice, "calibration")))
    prop |= dict(zip(["eval_inv", "eval_fill", "_"], A.totals(prop_choice, "evaluation")))

    # frontier
    lo = arr[("calibration", "inv_value")].min(axis=1).sum()
    hi = arr[("calibration", "inv_value")].max(axis=1).sum()
    budgets = np.linspace(lo * 1.01, hi, C.FRONTIER_POINTS)
    frontier = []
    for level in ["item", "segment"]:
        for b in budgets:
            ch, status = A.solve(level, "max_fill", b)
            ci, cf, _ = A.totals(ch, "calibration")
            ei, ef, _ = A.totals(ch, "evaluation")
            frontier.append({"method": f"{level}-level optimum", "budget": b, "cal_inv": ci, "cal_fill": cf,
                             "eval_inv": ei, "eval_fill": ef, "status": status})
        print(f"  frontier {level}: {time.time() - t0:.0f}s")
    frontier = pd.DataFrame(frontier)

    # decision scenarios (targets set on the calibration year)
    cal_cur, ev_cur = cur.loc["calibration"], cur.loc["evaluation"]
    scen_defs = [
        ("Equal service: match today's fill at least inventory", "min_inv", float(cal_cur.fill)),
        ("Equal budget: best fill on today's inventory", "max_fill", float(cal_cur.inv)),
        (f"Target: {C.SERVICE_TARGET_FILL:.0%} fill at least inventory", "min_inv", C.SERVICE_TARGET_FILL),
    ]
    scen_rows, alloc_items, alloc_segs = [], [], []
    for name, mode, target in scen_defs:
        for level in ["item", "segment"]:
            ch, status = A.solve(level, mode, target)
            ci, cf, _ = A.totals(ch, "calibration")
            ei, ef, _ = A.totals(ch, "evaluation")
            scen_rows.append({"scenario": name, "level": level, "status": status,
                              "cal_inventory": ci, "cal_fill_pct": cf * 100,
                              "eval_inventory": ei, "eval_fill_pct": ef * 100,
                              "eval_inventory_vs_today_pct": (ei / ev_cur.inv - 1) * 100,
                              "eval_fill_vs_today_pp": (ef - ev_cur.fill) * 100})
            chosen = np.asarray(csl)[ch]
            if level == "item":
                alloc_items.append(keys[["item_id", "dc_id", "cat_id", "abc", "segment"]].assign(
                    scenario=name, csl=chosen))
            else:
                s = pd.DataFrame({"segment": keys["segment"], "csl": chosen}).drop_duplicates("segment")
                s = s.merge(keys.groupby("segment").size().rename("item_dcs"), on="segment")
                alloc_segs.append(s.assign(scenario=name))
    scen = pd.DataFrame(scen_rows)
    alloc_items = pd.concat(alloc_items, ignore_index=True)
    alloc_segs = pd.concat(alloc_segs, ignore_index=True)

    for name, df in [("budget_frontier", pd.concat([frontier, uniform], ignore_index=True)),
                     ("budget_scenarios", scen), ("budget_allocation_segment", alloc_segs),
                     ("budget_allocation_item", alloc_items)]:
        con.register("tmp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
        con.execute(f"COPY {name} TO '{(C.PROCESSED_DIR / f'{name}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")

    write_report(frontier, uniform, scen, alloc_items, alloc_segs, cur, prop, A, arr, csl)
    figures(frontier, uniform, scen, cur, prop)
    con.close()
    print(f"Done in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- reading the frontier
def curve(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluation-year curve made monotone (upper envelope), sorted by inventory."""
    c = df.sort_values("eval_inv")[["eval_inv", "eval_fill"]].copy()
    c["eval_fill"] = c["eval_fill"].cummax()
    return c


def inv_at_fill(df: pd.DataFrame, fill: float) -> float:
    c = curve(df)
    if fill < c["eval_fill"].min() or fill > c["eval_fill"].max():
        return np.nan
    return float(np.interp(fill, c["eval_fill"], c["eval_inv"]))


def fill_at_inv(df: pd.DataFrame, inv: float) -> float:
    c = curve(df)
    if inv < c["eval_inv"].min():
        return np.nan
    return float(np.interp(inv, c["eval_inv"], c["eval_fill"]))   # flat beyond the largest budget


def reading_table(frontier, uniform, cur) -> pd.DataFrame:
    ev = cur.loc["evaluation"]
    rows = []
    for name, df in [("item-level optimum", frontier[frontier.method == "item-level optimum"]),
                     ("segment-level optimum", frontier[frontier.method == "segment-level optimum"]),
                     ("uniform service level", uniform)]:
        i_eq, i_tg, f_eq = inv_at_fill(df, ev.fill), inv_at_fill(df, C.SERVICE_TARGET_FILL), fill_at_inv(df, ev.inv)
        rows.append({"allocation": name,
                     "inventory_at_today_fill": i_eq, "released_vs_today": ev.inv - i_eq,
                     "released_pct": (1 - i_eq / ev.inv) * 100,
                     "inventory_at_97_target": i_tg, "target_vs_today_pct": (i_tg / ev.inv - 1) * 100,
                     "fill_at_today_inventory_pct": f_eq * 100})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def write_report(frontier, uniform, scen, alloc_items, alloc_segs, cur, prop, A, arr, csl) -> None:
    ev_cur = cur.loc["evaluation"]
    sc = scen.copy()
    money = {c: ",.0f" for c in ["cal_inventory", "eval_inventory"]}
    pct = {c: ".1f" for c in ["cal_fill_pct", "eval_fill_pct", "eval_inventory_vs_today_pct"]}
    sc_fmt = money | pct | {"eval_fill_vs_today_pp": "+.1f"}

    seg_tbl = alloc_segs.pivot_table(index="segment", columns="scenario", values="csl").reindex(A.segments)
    seg_tbl.columns = [c.split(":")[0] for c in seg_tbl.columns]
    seg_tbl = (seg_tbl * 100).reset_index()
    n_items = alloc_segs.drop_duplicates("segment").set_index("segment")["item_dcs"]
    seg_tbl.insert(1, "item_dcs", seg_tbl["segment"].map(n_items))

    # where does the item-level optimum put service? (equal-budget scenario)
    eb = alloc_items[alloc_items["scenario"].str.startswith("Equal budget")].copy()
    eb["row"] = np.arange(len(eb))
    k = np.array([csl.index(c) for c in eb["csl"]])
    rows = np.arange(len(eb))
    eb["eval_fill"] = arr[("evaluation", "filled")][rows, k]
    eb["eval_dem"] = arr[("evaluation", "demand")][:, 0]
    eb["eval_inv"] = arr[("evaluation", "inv_value")][rows, k]
    mix = (eb.groupby("cat_id").agg(item_dcs=("item_id", "size"), median_csl=("csl", "median"),
                                    share_at_80=("csl", lambda x: (x <= 0.80).mean() * 100),
                                    share_at_99plus=("csl", lambda x: (x >= 0.99).mean() * 100),
                                    eval_fill=("eval_fill", "sum"), eval_dem=("eval_dem", "sum"),
                                    eval_inv=("eval_inv", "sum")).reset_index())
    mix["eval_fill_pct"] = mix["eval_fill"] / mix["eval_dem"] * 100
    mix = mix.drop(columns=["eval_fill", "eval_dem"])
    mix_abc = (eb.assign(abc=eb["abc"].fillna("New")).groupby("abc")
               .agg(item_dcs=("item_id", "size"), median_csl=("csl", "median"),
                    share_at_80=("csl", lambda x: (x <= 0.80).mean() * 100),
                    share_at_99plus=("csl", lambda x: (x >= 0.99).mean() * 100)).reset_index())

    fr = frontier.copy()
    for c in ["cal_fill", "eval_fill"]:
        fr[c] *= 100
    un = uniform.copy()
    for c in ["cal_fill", "eval_fill"]:
        un[c] *= 100

    lines = [
        "# Budget optimisation profile (auto-generated)",
        "",
        f"_Generated by `scripts/07_budget_optimization.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
        "Do not edit by hand._",
        "",
        "Multiple-choice knapsack (PuLP, HiGHS): one cycle-service level per item-DC (or per segment) from "
        f"{', '.join(f'{c:g}' for c in csl)}. Options = Phase 4 simulation of the proposed policy. Chosen on "
        "the calibration year, scored on the evaluation year. "
        f"{A.free.sum():,} item-DCs optimised; {(~A.free).sum():,} with no calibration-year demand fixed at the "
        "New-item service level. Inventory = average on-hand at cost (synthetic unit costs).",
        "",
        f"Today (current rule), evaluation year: fill {ev_cur.fill:.1%}, inventory ${ev_cur.inv:,.0f}. "
        f"Phase 4 proposed policy (cost-chosen CSL by ABC): fill {prop['eval_fill']:.1%}, "
        f"inventory ${prop['eval_inv']:,.0f}.",
        "",
        "## Reading the evaluation-year frontier (out of sample)",
        "",
        f"Inventory needed to match today's evaluation-year fill ({ev_cur.fill:.1%}) and the "
        f"{C.SERVICE_TARGET_FILL:.0%} target, and the fill reachable on today's inventory "
        f"(${ev_cur.inv:,.0f}), interpolated on each evaluation-year curve.",
        "",
        md_table(reading_table(frontier, uniform, cur),
                 {"inventory_at_today_fill": ",.0f", "released_vs_today": ",.0f", "released_pct": ".1f",
                  "inventory_at_97_target": ",.0f", "target_vs_today_pct": "+.1f",
                  "fill_at_today_inventory_pct": ".1f"}),
        "",
        "## Decision scenarios (targets set on the calibration year, results on the evaluation year)",
        "",
        "The equal-service target is today's calibration-year fill; today's rule happened to do better in the "
        "evaluation year, so these allocations land slightly below today's evaluation-year fill.",
        "",
        md_table(sc.drop(columns=["status"]), sc_fmt),
        "",
        f"Solver status for all scenario solves: {', '.join(sorted(scen['status'].unique()))}.",
        "",
        "## Segment-level service levels by scenario (CSL %)",
        "",
        md_table(seg_tbl, {c: ".1f" for c in seg_tbl.columns if c not in ("segment", "item_dcs")}),
        "",
        "## Item-level optimum on today's budget: where the service goes",
        "",
        md_table(mix, {"median_csl": ".3f", "share_at_80": ".1f", "share_at_99plus": ".1f", "eval_inv": ",.0f",
                       "eval_fill_pct": ".1f"}),
        "",
        md_table(mix_abc, {"median_csl": ".3f", "share_at_80": ".1f", "share_at_99plus": ".1f"}),
        "",
        "`share_at_80` / `share_at_99plus` = % of item-DCs given the lowest (80%) / a 99%+ service option.",
        "",
        "## Efficient frontier (budget sweep)",
        "",
        md_table(fr[["method", "budget", "cal_inv", "cal_fill", "eval_inv", "eval_fill", "status"]],
                 {"budget": ",.0f", "cal_inv": ",.0f", "cal_fill": ".2f", "eval_inv": ",.0f", "eval_fill": ".2f"}),
        "",
        "## Uniform service level (reference)",
        "",
        md_table(un[["csl", "cal_inv", "cal_fill", "eval_inv", "eval_fill"]],
                 {"csl": ".3f", "cal_inv": ",.0f", "cal_fill": ".2f", "eval_inv": ",.0f", "eval_fill": ".2f"}),
        "",
    ]
    (C.DOCS_DIR / "optimization_profile.md").write_text("\n".join(lines))
    print(f"Wrote {C.DOCS_DIR / 'optimization_profile.md'}")


def figures(frontier, uniform, scen, cur, prop) -> None:
    import matplotlib.pyplot as plt
    import plot_style as P
    P.apply()
    ev = cur.loc["evaluation"]
    fig, ax = plt.subplots(figsize=(8.6, 5))
    un = uniform.sort_values("eval_inv")
    ax.plot(un["eval_inv"] / 1e6, un["eval_fill"] * 100, color=P.INK_2, lw=1.5, ls=(0, (6, 4)), zorder=1,
            label="Same service level for every item")
    for method, color in [("segment-level optimum", P.SERIES[2]), ("item-level optimum", P.SERIES[0])]:
        f = frontier[frontier.method == method].sort_values("eval_inv")
        ax.plot(f["eval_inv"] / 1e6, f["eval_fill"] * 100, color=color, lw=2, zorder=2,
                label=method.replace("-level optimum", "-level optimum").capitalize())
        ax.scatter(f["eval_inv"] / 1e6, f["eval_fill"] * 100, s=22, color=color, edgecolor=P.SURFACE, lw=1.2, zorder=3)
    ax.scatter([ev.inv / 1e6], [ev.fill * 100], s=90, color=P.SERIES[1], edgecolor=P.SURFACE, lw=2, zorder=5,
               label="Today's rule")
    ax.scatter([prop["eval_inv"] / 1e6], [prop["eval_fill"] * 100], s=70, facecolor=P.SURFACE, edgecolor=P.INK,
               lw=1.8, zorder=5, label="Phase 4 proposal (cost-optimal)")
    item_f = frontier[frontier.method == "item-level optimum"]
    inv_eq = inv_at_fill(item_f, ev.fill)
    fill_eq = fill_at_inv(item_f, ev.inv)
    arrow = dict(arrowstyle="-|>", color=P.INK, lw=1.2, shrinkA=6, shrinkB=3, mutation_scale=10)
    ax.annotate("", xy=(inv_eq / 1e6, ev.fill * 100), xytext=(ev.inv / 1e6, ev.fill * 100), arrowprops=arrow)
    ax.text((inv_eq + ev.inv) / 2e6, ev.fill * 100 - 0.22,
            f"same fill: ${(ev.inv - inv_eq) / 1e6:.2f}M less ({1 - inv_eq / ev.inv:.0%})",
            ha="center", va="top", fontsize=8.5, color=P.INK)
    ax.annotate("", xy=(ev.inv / 1e6, fill_eq * 100), xytext=(ev.inv / 1e6, ev.fill * 100), arrowprops=arrow)
    ax.text(ev.inv / 1e6 - 0.012, (ev.fill + 0.3 * (fill_eq - ev.fill)) * 100, f"same inventory:\n{fill_eq:.1%} fill",
            ha="right", va="center", fontsize=8.5, color=P.INK)
    ax.axhline(C.SERVICE_TARGET_FILL * 100, color=P.INK_2, lw=1, ls=(0, (2, 3)))
    ax.text(ax.get_xlim()[1], C.SERVICE_TARGET_FILL * 100 + 0.12, f"target {C.SERVICE_TARGET_FILL:.0%} ",
            ha="right", fontsize=8.5, color=P.INK_2)
    ax.set_xlabel("Average inventory at cost ($M)")
    ax.set_ylabel("Fill rate (%)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", fontsize=8.5, bbox_to_anchor=(1, 0.02))
    P.header(fig, f"Optimised allocation: today's service on ${(ev.inv - inv_eq) / 1e6:.2f}M less inventory, "
                  f"or {fill_eq:.1%} fill on today's budget",
             "Efficient frontier, evaluation year (allocations chosen on the prior year); each point is one budget")
    P.footnote(fig, P.SOURCE_NOTE + " Costs and lead times are synthetic assumptions.")
    P.save(fig, "efficient_frontier.png")


if __name__ == "__main__":
    main()

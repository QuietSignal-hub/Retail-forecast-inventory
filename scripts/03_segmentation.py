"""Phase 2b — demand segmentation at the planning grain (item x DC).

Uses stockout-adjusted weekly demand (fact_demand_weekly_dc_clean.units_adj) in
the segmentation window: the SEGMENT_WEEKS complete weeks before the evaluation
year, i.e. only what a planner would know when setting next year's policy.

    ABC  — annualised demand value (units_adj x price), cumulative share cut-offs.
    XYZ  — coefficient of variation of weekly demand.
    SB   — Syntetos-Boylan class from ADI (average demand interval, weeks) and
           CV^2 of non-zero weekly demand: smooth / erratic / intermittent / lumpy.

Item-DCs with fewer than MIN_SEGMENT_WEEKS active weeks are "NEW" (insufficient
history); those with no active week in the window are "INACTIVE".
To show what stockout cleaning changes, XYZ and SB are also computed on raw
(uncleaned) weekly sales and cross-tabulated.

Outputs: table `segments` (warehouse + parquet), docs/segmentation_profile.md.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as C
from common import connect, md_table, windows


def demand_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per item-DC weekly demand statistics on column `col`."""
    g = df.groupby(["item_id", "dc_id"])[col]
    nz = df[df[col] > 0].groupby(["item_id", "dc_id"])[col]
    out = pd.DataFrame({
        "weeks_active": g.size(),
        "mean_weekly": g.mean(),
        "std_weekly": g.std(ddof=1),
        "nonzero_weeks": nz.size(),
        "nz_mean": nz.mean(),
        "nz_std": nz.std(ddof=1),
    })
    out["nonzero_weeks"] = out["nonzero_weeks"].fillna(0).astype(int)
    out["cv"] = out["std_weekly"] / out["mean_weekly"].replace(0, np.nan)
    out["adi"] = out["weeks_active"] / out["nonzero_weeks"].replace(0, np.nan)
    out["cv2"] = (out["nz_std"].fillna(0) / out["nz_mean"]) ** 2
    return out


def xyz(cv: pd.Series) -> pd.Series:
    lo, hi = C.XYZ_CUTOFFS
    return pd.Series(np.select([cv < lo, cv < hi, cv >= hi], ["X", "Y", "Z"], default=None), index=cv.index)


def sb_class(adi: pd.Series, cv2: pd.Series) -> pd.Series:
    a, c = adi >= C.SB_ADI_CUTOFF, cv2 >= C.SB_CV2_CUTOFF
    lab = np.select([~a & ~c, ~a & c, a & ~c, a & c], ["smooth", "erratic", "intermittent", "lumpy"], default=None)
    lab = np.where(adi.isna(), None, lab)
    return pd.Series(lab, index=adi.index)


def main() -> None:
    con = connect()
    win = windows(con)
    print(f"Segmentation window: {win.seg_start} .. {win.seg_end} (week starts); "
          f"evaluation year {win.eval_start} .. {win.eval_end}")

    clean = con.execute(f"""
        SELECT item_id, dc_id, week_start, units, units_adj,
               coalesce(sell_price, avg(sell_price) OVER (PARTITION BY item_id, dc_id)) AS sell_price
        FROM fact_demand_weekly_dc_clean
        WHERE week_start BETWEEN DATE '{win.seg_start}' AND DATE '{win.seg_end}'
    """).df()
    raw = con.execute(f"""
        SELECT item_id, dc_id, week_start, units
        FROM fact_demand_weekly_dc
        WHERE week_start BETWEEN DATE '{win.seg_start}' AND DATE '{win.seg_end}'
    """).df()
    universe = con.execute("""
        SELECT i.item_id, i.dept_id, i.cat_id, s.dc_id
        FROM dim_item i CROSS JOIN (SELECT DISTINCT dc_id FROM dim_store) s
    """).df()
    eval_active = con.execute(f"""
        SELECT item_id, dc_id, count(*) AS eval_weeks_active, sum(units_adj) AS eval_units_adj
        FROM fact_demand_weekly_dc_clean
        WHERE week_start >= DATE '{win.eval_start}' GROUP BY ALL
    """).df()

    clean["value"] = clean["units_adj"] * clean["sell_price"]
    st = demand_stats(clean, "units_adj")
    st["annual_value"] = clean.groupby(["item_id", "dc_id"])["value"].sum() / st["weeks_active"] * 52
    st["censored_weeks_share"] = (clean.assign(c=clean.units_adj > clean.units + 1e-9)
                                  .groupby(["item_id", "dc_id"])["c"].mean())
    raw_st = demand_stats(raw, "units").add_prefix("raw_")

    seg = (universe.merge(st.reset_index(), on=["item_id", "dc_id"], how="left")
                   .merge(raw_st.reset_index(), on=["item_id", "dc_id"], how="left")
                   .merge(eval_active, on=["item_id", "dc_id"], how="left"))
    seg["weeks_active"] = seg["weeks_active"].fillna(0).astype(int)
    seg["eval_weeks_active"] = seg["eval_weeks_active"].fillna(0).astype(int)

    eligible = (seg.weeks_active >= C.MIN_SEGMENT_WEEKS) & (seg.mean_weekly > 0)
    seg["status"] = np.select(
        [eligible, seg.weeks_active >= C.MIN_SEGMENT_WEEKS, seg.weeks_active > 0],
        ["segmented", "no_demand", "new"], default="inactive")

    # ABC on annualised demand value, eligible item-DCs only (network-wide ranking)
    e = seg[eligible].sort_values("annual_value", ascending=False)
    cum = e["annual_value"].cumsum() / e["annual_value"].sum()
    # an item is A if the cumulative share *before* it is below the A cut-off
    prev = cum.shift(fill_value=0)
    a_cut, b_cut = C.ABC_CUTOFFS
    seg.loc[e.index, "abc"] = np.select([prev < a_cut, prev < b_cut], ["A", "B"], default="C")
    seg.loc[e.index, "value_cum_share"] = cum
    seg.loc[eligible, "xyz"] = xyz(seg.loc[eligible, "cv"])
    seg.loc[eligible, "sb_class"] = sb_class(seg.loc[eligible, "adi"], seg.loc[eligible, "cv2"])
    seg.loc[eligible, "raw_xyz"] = xyz(seg.loc[eligible, "raw_cv"])
    seg.loc[eligible, "raw_sb_class"] = sb_class(seg.loc[eligible, "raw_adi"], seg.loc[eligible, "raw_cv2"])
    seg["segment"] = np.where(eligible, seg["abc"].fillna("") + seg["xyz"].fillna(""),
                              seg["status"].str.upper())

    cols = ["item_id", "dept_id", "cat_id", "dc_id", "status", "segment", "abc", "xyz", "sb_class",
            "weeks_active", "nonzero_weeks", "mean_weekly", "std_weekly", "cv", "adi", "cv2",
            "annual_value", "value_cum_share", "censored_weeks_share",
            "raw_cv", "raw_adi", "raw_cv2", "raw_xyz", "raw_sb_class",
            "eval_weeks_active", "eval_units_adj"]
    seg = seg[cols].sort_values(["dc_id", "item_id"]).reset_index(drop=True)

    con.register("seg_df", seg)
    con.execute("CREATE OR REPLACE TABLE segments AS SELECT * FROM seg_df")
    con.execute(f"COPY segments TO '{(C.PROCESSED_DIR / 'segments.parquet').as_posix()}' "
                "(FORMAT parquet, COMPRESSION zstd)")
    grain = grain_comparison(con, win, seg)
    write_profile(seg, win, grain)
    figures(seg, grain, win)
    con.close()
    print(f"Wrote segments ({len(seg):,} item-DCs) and {C.DOCS_DIR / 'segmentation_profile.md'}")


def grain_comparison(con, win, seg: pd.DataFrame) -> pd.DataFrame:
    """Syntetos-Boylan mix at item x store x week vs. item x DC x week (same window, same rules)."""
    store = con.execute(f"""
        WITH w AS (
            SELECT d.item_id, d.store_id, d.wm_yr_wk, sum(d.units_adj) AS u
            FROM stg_day_status d JOIN dim_week w USING (wm_yr_wk)
            WHERE w.is_complete AND d.status <> 'out_of_assortment'
              AND w.week_start BETWEEN DATE '{win.seg_start}' AND DATE '{win.seg_end}'
            GROUP BY ALL)
        SELECT item_id, store_id, count(*) AS n, count(*) FILTER (WHERE u > 0) AS nz,
               avg(u) FILTER (WHERE u > 0) AS m, coalesce(stddev_samp(u) FILTER (WHERE u > 0), 0) AS sd,
               avg((u = 0)::INT) AS zero_week_share
        FROM w GROUP BY ALL
        HAVING count(*) >= {C.MIN_SEGMENT_WEEKS} AND sum(u) > 0
    """).df()
    store_cls = sb_class(store["n"] / store["nz"], (store["sd"] / store["m"]) ** 2)
    dc = seg[seg.status == "segmented"]
    order = ["smooth", "erratic", "intermittent", "lumpy"]
    rows = []
    for name, cls, zero_share in [
        ("item x store x week", store_cls, store["zero_week_share"].mean()),
        ("item x DC x week (planning grain)", dc["sb_class"], 1 - (dc["nonzero_weeks"] / dc["weeks_active"]).mean()),
    ]:
        mix = cls.value_counts(normalize=True).reindex(order, fill_value=0) * 100
        rows.append({"grain": name, "series": len(cls), "avg_zero_week_pct": zero_share * 100, **mix.to_dict()})
    return pd.DataFrame(rows)


def write_profile(seg: pd.DataFrame, win, grain: pd.DataFrame) -> None:
    s = seg[seg.status == "segmented"].copy()
    s["units_52w"] = s["mean_weekly"] * 52
    tot_val, tot_units = s["annual_value"].sum(), s["units_52w"].sum()

    status = (seg.groupby("status").agg(item_dcs=("item_id", "size"),
                                        active_in_eval_year=("eval_weeks_active", lambda x: int((x > 0).sum())))
              .reindex(["segmented", "new", "no_demand", "inactive"]).dropna().reset_index())

    def grid(values: str, agg: str, norm: float | None) -> pd.DataFrame:
        t = s.pivot_table(index="abc", columns="xyz", values=values, aggfunc=agg, fill_value=0)
        t = t.reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)
        if norm:
            t = t / norm * 100
        t["total"] = t.sum(axis=1)
        t.loc["total"] = t.sum()
        return t.reset_index().rename(columns={"index": "abc"})

    n_grid = grid("item_id", "count", None)
    v_grid = grid("annual_value", "sum", tot_val)
    u_grid = grid("units_52w", "sum", tot_units)

    abc_tbl = (s.groupby("abc").agg(item_dcs=("item_id", "size"), annual_value=("annual_value", "sum"),
                                    mean_weekly_units=("mean_weekly", "median"),
                                    median_cv=("cv", "median"),
                                    pct_censored_weeks=("censored_weeks_share", "mean"))
               .reset_index())
    abc_tbl["value_share_pct"] = abc_tbl["annual_value"] / tot_val * 100
    abc_tbl["pct_censored_weeks"] *= 100
    abc_tbl = abc_tbl[["abc", "item_dcs", "value_share_pct", "mean_weekly_units", "median_cv", "pct_censored_weeks"]]
    abc_tbl = abc_tbl.rename(columns={"mean_weekly_units": "median_weekly_units"})

    sb = (pd.crosstab(s["abc"], s["sb_class"]).reindex(columns=["smooth", "erratic", "intermittent", "lumpy"],
                                                       fill_value=0))
    sb["total"] = sb.sum(axis=1)
    sb = sb.reset_index()
    sb_cat = pd.crosstab(s["cat_id"], s["sb_class"], normalize="index").reindex(
        columns=["smooth", "erratic", "intermittent", "lumpy"], fill_value=0) * 100
    sb_cat = sb_cat.reset_index()

    xyz_change = pd.crosstab(s["raw_xyz"], s["xyz"]).reindex(index=["X", "Y", "Z"], columns=["X", "Y", "Z"],
                                                              fill_value=0)
    xyz_change.index.name = "raw \\ cleaned"
    xyz_change = xyz_change.reset_index()
    sb_change = pd.crosstab(s["raw_sb_class"], s["sb_class"]).reindex(
        index=["smooth", "erratic", "intermittent", "lumpy"], columns=["smooth", "erratic", "intermittent", "lumpy"],
        fill_value=0)
    sb_change.index.name = "raw \\ cleaned"
    sb_change = sb_change.reset_index()
    n_xyz_changed = int((s["raw_xyz"] != s["xyz"]).sum())
    n_sb_changed = int((s["raw_sb_class"] != s["sb_class"]).sum())

    # ABC cut-off sensitivity (same ranking, different cumulative-share cut-offs)
    ranked = s.sort_values("annual_value", ascending=False)
    prev_share = (ranked["annual_value"].cumsum() / ranked["annual_value"].sum()).shift(fill_value=0)
    abc_sens = []
    for a_cut, b_cut in [(0.70, 0.90), (0.80, 0.95), (0.80, 0.90)]:
        lab = np.select([prev_share < a_cut, prev_share < b_cut], ["A", "B"], default="C")
        vc = pd.Series(lab).value_counts()
        abc_sens.append({"cut_offs": f"{a_cut:.0%} / {b_cut:.0%}" + (" (used)" if (a_cut, b_cut) == C.ABC_CUTOFFS else ""),
                         "A": vc.get("A", 0), "B": vc.get("B", 0), "C": vc.get("C", 0)})
    abc_sens = pd.DataFrame(abc_sens)
    xyz_sens = []
    for lo, hi in [(0.4, 0.8), (0.5, 1.0), (0.6, 1.2)]:
        cv = s["cv"]
        xyz_sens.append({"cv_cut_offs": f"{lo} / {hi}" + (" (used)" if (lo, hi) == C.XYZ_CUTOFFS else ""),
                         "X": int((cv < lo).sum()), "Y": int(((cv >= lo) & (cv < hi)).sum()), "Z": int((cv >= hi).sum())})
    xyz_sens = pd.DataFrame(xyz_sens)

    pct = {c: ".1f" for c in ["X", "Y", "Z", "total"]}
    lines = [
        "# Segmentation profile (auto-generated)",
        "",
        f"_Generated by `scripts/03_segmentation.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
        "Do not edit by hand._",
        "",
        f"Grain: item x DC. Window: {C.SEGMENT_WEEKS} complete weeks, week starts {win.seg_start} to "
        f"{win.seg_end} (before the evaluation year starting {win.eval_start}). Demand: stockout-adjusted "
        "weekly units; out-of-assortment weeks excluded.",
        f"Cut-offs: ABC on annualised demand value at {C.ABC_CUTOFFS[0]:.0%} / {C.ABC_CUTOFFS[1]:.0%} cumulative "
        f"share; XYZ on CV at {C.XYZ_CUTOFFS[0]} / {C.XYZ_CUTOFFS[1]}; Syntetos-Boylan ADI {C.SB_ADI_CUTOFF}, "
        f"CV² {C.SB_CV2_CUTOFF}; minimum {C.MIN_SEGMENT_WEEKS} active weeks.",
        "",
        "## Coverage",
        "",
        md_table(status),
        "",
        "`new` = 1 to "
        f"{C.MIN_SEGMENT_WEEKS - 1} active weeks in the window; `inactive` = none (launched later or out of "
        "assortment throughout).",
        "",
        "## ABC summary",
        "",
        md_table(abc_tbl, {"value_share_pct": ".1f", "median_weekly_units": ".1f", "median_cv": ".2f",
                           "pct_censored_weeks": ".1f"}),
        "",
        "`pct_censored_weeks` = share of active weeks with at least one imputed stockout store-day.",
        "",
        "## ABC x XYZ — number of item-DCs",
        "",
        md_table(n_grid),
        "",
        "## ABC x XYZ — % of annual demand value",
        "",
        md_table(v_grid, pct),
        "",
        "## ABC x XYZ — % of annual units",
        "",
        md_table(u_grid, pct),
        "",
        "## ABC x demand pattern (Syntetos-Boylan) — number of item-DCs",
        "",
        md_table(sb),
        "",
        "## Demand pattern by grain — % of series",
        "",
        "Same window, cleaning and classification rules; only the aggregation level differs.",
        "",
        md_table(grain, {c: ".1f" for c in ["avg_zero_week_pct", "smooth", "erratic", "intermittent", "lumpy"]}),
        "",
        "## Demand pattern by category — % of item-DCs",
        "",
        md_table(sb_cat, {c: ".1f" for c in ["smooth", "erratic", "intermittent", "lumpy"]}),
        "",
        "## Effect of stockout cleaning on classification",
        "",
        f"XYZ class changed for {n_xyz_changed:,} of {len(s):,} item-DCs ({n_xyz_changed / len(s):.1%}); "
        f"demand-pattern class changed for {n_sb_changed:,} ({n_sb_changed / len(s):.1%}).",
        "",
        "XYZ (rows = raw sales, columns = cleaned demand):",
        "",
        md_table(xyz_change),
        "",
        "Demand pattern (rows = raw sales, columns = cleaned demand):",
        "",
        md_table(sb_change),
        "",
        "## Sensitivity of class sizes to cut-offs (number of item-DCs)",
        "",
        md_table(abc_sens),
        "",
        md_table(xyz_sens),
        "",
    ]
    (C.DOCS_DIR / "segmentation_profile.md").write_text("\n".join(lines))


def figures(seg: pd.DataFrame, grain: pd.DataFrame, win) -> None:
    import matplotlib.pyplot as plt
    import plot_style as P
    P.apply()
    s = seg[seg.status == "segmented"]

    # 1) ABC x XYZ: share of item-DCs vs share of demand value
    panels = [
        ("Share of item-DCs", s.pivot_table(index="abc", columns="xyz", values="item_id", aggfunc="count")),
        ("Share of annual demand value", s.pivot_table(index="abc", columns="xyz", values="annual_value", aggfunc="sum")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    for ax, (title, t) in zip(axes, panels):
        t = t.reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"]).fillna(0)
        share = t / t.values.sum() * 100
        ax.imshow(share.values, cmap=P.SEQ_BLUE, vmin=0, vmax=75, aspect="auto")
        for i in range(3):
            for j in range(3):
                v = share.values[i, j]
                rgba = P.SEQ_BLUE(min(v, 75) / 75)
                hexc = "#{:02x}{:02x}{:02x}".format(*(int(c * 255) for c in rgba[:3]))
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=11, color=P.label_ink(hexc))
        # 2px surface gap between cells
        for k in (0.5, 1.5):
            ax.axhline(k, color=P.SURFACE, lw=3)
            ax.axvline(k, color=P.SURFACE, lw=3)
        ax.set_xticks(range(3), ["X  stable\n(CV < 0.5)", "Y  variable\n(0.5–1.0)", "Z  erratic\n(CV ≥ 1.0)"])
        ax.set_yticks(range(3), ["A  top 80%\nof value", "B  next 15%", "C  last 5%"])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, fontsize=10.5, fontweight="bold", loc="left", pad=6)
    fig.tight_layout(w_pad=3)
    ax_n = (s.abc.eq("A") & s.xyz.eq("X")).mean() * 100
    ax_v = s.loc[s.abc.eq("A") & s.xyz.eq("X"), "annual_value"].sum() / s["annual_value"].sum() * 100
    P.header(fig, f"Stable A items: {ax_n:.0f}% of item-DCs, {ax_v:.0f}% of demand value",
             f"ABC (demand value) × XYZ (week-to-week variability), {len(s):,} item-DCs, "
             f"segmentation year {win.seg_start:%b %Y}–{win.seg_end:%b %Y}")
    P.footnote(fig, P.SOURCE_NOTE + " Stockout-adjusted weekly demand at item × DC level.")
    P.save(fig, "abc_xyz_matrix.png")

    # 2) Demand pattern by grain: 100% stacked horizontal bars
    order = ["smooth", "erratic", "intermittent", "lumpy"]
    g = grain.copy()
    g["label"] = ["Item × store × week", "Item × DC × week\n(planning grain)"]
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.grid(False)
    ypos = [1, 0]
    for y, (_, r) in zip(ypos, g.iterrows()):
        left = 0.0
        for k, cls in enumerate(order):
            w = r[cls]
            ax.barh(y, w, left=left, height=0.3, color=P.SERIES[k], edgecolor=P.SURFACE, linewidth=2)
            if w >= 2.5:
                ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=9 if w >= 5 else 8,
                        color=P.label_ink(P.SERIES[k]))
            left += w
    ax.set_yticks(ypos, g["label"])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=P.SERIES[k]) for k in range(4)]
    ax.legend(handles, [c.capitalize() for c in order], ncol=4, loc="upper left",
              bbox_to_anchor=(0, -0.18), handlelength=1, handleheight=1)
    P.header(fig, "Intermittency fades at the planning grain",
             "Syntetos–Boylan demand pattern, % of series, same year and rules; only the aggregation level differs")
    P.footnote(fig, P.SOURCE_NOTE)
    P.save(fig, "demand_pattern_by_grain.png")


if __name__ == "__main__":
    main()

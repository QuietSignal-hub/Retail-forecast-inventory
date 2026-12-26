"""Phase 3 — rolling-origin forecast backtest, method selection by segment, FVA.

Design (see docs/methodology.md §5):
  * grain item x DC x week; target = stockout-adjusted demand (units_adj)
  * two years of rolling origins, every ORIGIN_STEP weeks, horizon 1..HORIZON:
      calibration year (= segmentation window) -> choose a method per segment
      evaluation year (final 52 weeks)         -> confirm out of sample
  * every model is refit at every origin using only data up to that origin
  * metrics: WAPE, bias, MASE, tracking signal; FVA vs naive and vs the
    current 8-week moving average

Outputs: warehouse tables forecast_backtest, forecast_metrics, forecast_selection,
forecast_selected (+ parquet), docs/forecast_profile.md, charts.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np
import pandas as pd

import config as C
import forecast_models as FM
from common import connect, md_table, windows

H = C.HORIZON
MODELS = C.MODEL_ORDER


# ----------------------------------------------------------------------------- data
def load_panel(con):
    weeks = [r[0] for r in con.execute(
        "SELECT week_start FROM dim_week WHERE is_complete ORDER BY week_start").fetchall()]
    seg = con.execute("SELECT * FROM segments ORDER BY dc_id, item_id").df()
    df = con.execute("""
        SELECT item_id, dc_id, week_start, units_adj, units, sell_price,
               active_store_days, censored_share
        FROM fact_demand_weekly_dc_clean""").df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    idx = pd.MultiIndex.from_frame(seg[["item_id", "dc_id"]])
    cols = pd.to_datetime(pd.Index(weeks))

    def mat(col):
        return (df.pivot_table(index=["item_id", "dc_id"], columns="week_start", values=col, aggfunc="first")
                  .reindex(index=idx, columns=cols).to_numpy(dtype=float))

    panel = {"Y": mat("units_adj"), "U": mat("units"), "P": mat("sell_price"),
             "S": mat("active_store_days") / 7.0, "CS": mat("censored_share")}

    wk = con.execute("""
        SELECT w.week_start, w.snap_days_CA, w.snap_days_TX, w.snap_days_WI,
               count(*) FILTER (WHERE c.event_type_1 = 'Sporting'  OR c.event_type_2 = 'Sporting')  AS event_sporting,
               count(*) FILTER (WHERE c.event_type_1 = 'Cultural'  OR c.event_type_2 = 'Cultural')  AS event_cultural,
               count(*) FILTER (WHERE c.event_type_1 = 'National'  OR c.event_type_2 = 'National')  AS event_national,
               count(*) FILTER (WHERE c.event_type_1 = 'Religious' OR c.event_type_2 = 'Religious') AS event_religious
        FROM dim_week w JOIN dim_calendar c USING (wm_yr_wk)
        WHERE w.is_complete GROUP BY ALL ORDER BY w.week_start""").df()
    ws = pd.to_datetime(wk["week_start"])
    xmas = pd.to_datetime(ws.dt.year.astype(str) + "-12-25")
    xmas = xmas.where(xmas >= ws, pd.to_datetime((ws.dt.year + 1).astype(str) + "-12-25"))
    cal = {k: wk[k].to_numpy(dtype=float) for k in
           ["event_sporting", "event_cultural", "event_national", "event_religious"]}
    cal["weeks_to_xmas"] = ((xmas - ws).dt.days / 7).to_numpy()
    cal["week_of_year"] = ws.dt.isocalendar().week.to_numpy(dtype=float)
    cal["month"] = (ws + pd.Timedelta(days=3)).dt.month.to_numpy(dtype=float)
    state = seg["dc_id"].str[-2:].to_numpy()
    snap = np.vstack([wk[f"snap_days_{s}"].to_numpy(dtype=float) for s in state])
    static = {k: pd.Categorical(seg[c]).codes.astype(float)
              for k, c in [("cat", "cat_id"), ("dept", "dept_id"), ("dc", "dc_id")]}
    return seg, cols, panel, cal, snap, static


def year_origins(cols, start) -> list[int]:
    first = int(np.where(cols == pd.Timestamp(start))[0][0])
    return [first - 1 + k * C.ORIGIN_STEP for k in range(52 // C.ORIGIN_STEP)]


# ----------------------------------------------------------------------------- models
def run_local(Y, origins) -> np.ndarray:
    chunks = np.array_split(np.arange(Y.shape[0]), 40)
    with Pool() as pool:
        parts = pool.map(FM.local_forecasts_chunk, [(Y[c], origins) for c in chunks])
    return np.concatenate(parts)                      # (S, n_local, n_origins, H)


def run_lightgbm(panel, cal, snap, static, origins, future_price: bool = True) -> tuple[np.ndarray, pd.DataFrame]:
    Y, P, S = panel["Y"], panel["P"], panel["S"]
    n_s = Y.shape[0]
    o_min = min(origins) - C.LGBM_TRAIN_WEEKS - H
    feat_origins = sorted(set(range(o_min, max(origins) + 1, C.LGBM_TRAIN_ORIGIN_STEP)) | set(origins))
    cols = FM.FEATURES + ["target", "scale", "origin", "series"]
    blocks = []
    for o in feat_origins:
        for h, f in FM.features_at_origin(o, Y, P, S, cal, static, snap, future_price).items():
            f = dict(f, origin=np.full(n_s, o, dtype=float), series=np.arange(n_s, dtype=float))
            blocks.append(np.column_stack([f[c] for c in cols]).astype(np.float32))
    X_all = np.concatenate(blocks)
    X_all[~np.isfinite(X_all)] = np.nan
    ci = {c: i for i, c in enumerate(cols)}
    nf = len(FM.FEATURES)
    cat_idx = [FM.FEATURES.index(c) for c in FM.CATEGORICAL]
    orig, hh, tgt, scl = X_all[:, ci["origin"]], X_all[:, ci["h"]], X_all[:, ci["target"]], X_all[:, ci["scale"]]
    is_train_origin = np.isin(orig, list(range(o_min, max(origins) + 1, C.LGBM_TRAIN_ORIGIN_STEP)))
    print(f"  LightGBM feature table: {X_all.shape[0]:,} rows x {nf} features")

    out = np.full((n_s, len(origins), H), np.nan)
    importances = []
    for j, O in enumerate(origins):
        t0 = time.time()
        tr = (is_train_origin & (orig >= O - C.LGBM_TRAIN_WEEKS) & (orig + hh <= O)
              & np.isfinite(tgt) & (scl > 0))
        params = {k: v for k, v in C.LGBM_PARAMS.items() if k != "n_estimators"}
        params |= {"seed": C.SEED, "num_threads": 0, "deterministic": True, "force_row_wise": True}
        ds = lgb.Dataset(X_all[tr, :nf], label=tgt[tr], weight=scl[tr], feature_name=FM.FEATURES,
                         categorical_feature=cat_idx, free_raw_data=True)
        booster = lgb.train(params, ds, num_boost_round=C.LGBM_PARAMS["n_estimators"])
        te = orig == O
        pred = np.clip(booster.predict(X_all[te, :nf]), 0, None)
        s_idx = X_all[te, ci["series"]].astype(int)
        h_idx = X_all[te, ci["h"]].astype(int) - 1
        sc = X_all[te, ci["scale"]]
        val = np.where(sc > 0, pred * sc, np.where(np.isfinite(sc), 0.0, np.nan))
        out[s_idx, j, h_idx] = val
        importances.append(booster.feature_importance("gain"))
        print(f"    origin {j + 1:>2}/{len(origins)}: trained on {tr.sum():,} rows in {time.time() - t0:.0f}s")
    imp = pd.DataFrame({"feature": FM.FEATURES, "gain_share": np.mean(importances, axis=0)})
    imp["gain_share"] /= imp["gain_share"].sum()
    return out, imp.sort_values("gain_share", ascending=False)


# ----------------------------------------------------------------------------- assembly
def assemble(seg, cols, panel, F, origins, year_of_origin) -> pd.DataFrame:
    """Long table: one row per series x model x origin x horizon with an observed actual."""
    n_s, n_m, n_o, _ = F.shape
    s, m, j, h = np.meshgrid(np.arange(n_s), np.arange(n_m), np.arange(n_o), np.arange(H), indexing="ij")
    s, m, j, h = s.ravel(), m.ravel(), j.ravel(), h.ravel()
    o = np.asarray(origins)[j]
    t = o + h + 1
    df = pd.DataFrame({
        "series": s.astype(np.int32), "model": m.astype(np.int8), "origin_idx": o.astype(np.int16),
        "h": (h + 1).astype(np.int8), "target_idx": t.astype(np.int16),
        "forecast": F[s, m, j, h], "actual": panel["Y"][s, t], "observed": panel["U"][s, t],
        "censored_share": panel["CS"][s, t], "year": np.asarray(year_of_origin)[j],
    })
    df = df[np.isfinite(df["actual"]) & np.isfinite(df["forecast"])].reset_index(drop=True)
    item_cat = pd.Categorical(seg["item_id"])
    dc_cat = pd.Categorical(seg["dc_id"])
    df["item_id"] = pd.Categorical.from_codes(item_cat.codes[df["series"]], item_cat.categories)
    df["dc_id"] = pd.Categorical.from_codes(dc_cat.codes[df["series"]], dc_cat.categories)
    df["model"] = pd.Categorical.from_codes(df["model"], MODELS + ["selected"])
    df["origin_week"] = cols[df["origin_idx"]]
    df["target_week"] = cols[df["target_idx"]]
    return df


def mase_scale(Y, first_target_idx: int) -> np.ndarray:
    """In-sample one-step naive MAE per series, using active weeks before the year starts."""
    out = np.full(Y.shape[0], np.nan)
    for i, y in enumerate(Y[:, :first_target_idx]):
        v = y[~np.isnan(y)]
        if v.size >= 2:
            out[i] = np.mean(np.abs(np.diff(v)))
    return out


# ----------------------------------------------------------------------------- metrics & selection
def selection_group(seg: pd.DataFrame) -> pd.Series:
    g = seg["abc"].fillna("") + seg["xyz"].fillna("")
    g = g.where(~seg["sb_class"].isin(["intermittent", "lumpy"]), "Intermittent/lumpy")
    # inactive in the segmentation year = no usable history at the start of the year -> treat as new
    g = g.where(seg["status"] == "segmented", "New")
    return g


GROUP_ORDER = ["AX", "AY", "AZ", "BX", "BY", "BZ", "CX", "CY", "CZ", "Intermittent/lumpy", "New", "Inactive"]


def metrics(con) -> pd.DataFrame:
    """WAPE, bias, MASE, tracking signal by year x model x group (+ 'All')."""
    return con.execute(f"""
        WITH per_series AS (
            SELECT year, model, grp, series,
                   sum(abs(forecast - actual)) AS abs_err, sum(forecast - actual) AS err,
                   sum(actual) AS act, count(*) AS n,
                   avg(abs(forecast - actual)) / any_value(mase_scale) AS mase,
                   sum(forecast - actual) / nullif(sum(actual), 0) AS series_bias
            FROM bt GROUP BY year, model, grp, series
        ),
        g AS (
            SELECT year, model, coalesce(grp, 'All') AS grp,
                   count(*) AS series, sum(n) AS forecasts,
                   sum(abs_err) / sum(act) AS wape,
                   sum(err) / sum(act) AS bias,
                   avg(mase) FILTER (WHERE isfinite(mase)) AS mase,
                   avg((abs(series_bias) > {C.SERIES_BIAS_LIMIT})::INT) FILTER (WHERE series_bias IS NOT NULL) AS biased_share,
                   sum(act) AS actual_units
            FROM per_series GROUP BY GROUPING SETS ((year, model, grp), (year, model))
        )
        SELECT * FROM g ORDER BY year, grp, model""").df()


def select_methods(met: pd.DataFrame) -> pd.DataFrame:
    cal = met[met.year == "calibration"]
    rows = []
    for grp, g in cal.groupby("grp"):
        g = g.set_index("model").reindex(MODELS).dropna(subset=["wape"])
        best = g["wape"].min()
        ok = g[(g["wape"] <= best + C.FVA_TOLERANCE_PP / 100) & (g["bias"].abs() <= C.BIAS_LIMIT)]
        chosen = ok.index[0] if len(ok) else g["wape"].idxmin()
        rows.append({"grp": grp, "selected_model": chosen, "best_model": g["wape"].idxmin(),
                     "cal_wape_selected": g.loc[chosen, "wape"], "cal_wape_best": best,
                     "cal_bias_selected": g.loc[chosen, "bias"], "cal_wape_ma8": g.loc["ma8", "wape"],
                     "cal_wape_naive": g.loc["naive", "wape"], "series": int(g["series"].max())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main() -> None:
    t_start = time.time()
    con = connect()
    win = windows(con)
    seg, cols, panel, cal, snap, static = load_panel(con)
    limit = int(os.environ.get("HM_FC_LIMIT", "0"))      # debug: run on the first N series only
    if limit:
        seg = seg.iloc[:limit].reset_index(drop=True)
        panel = {k: v[:limit] for k, v in panel.items()}
        snap = snap[:limit]
        static = {k: v[:limit] for k, v in static.items()}
    cal_origins = year_origins(cols, win.seg_start)
    eval_origins = year_origins(cols, win.eval_start)
    origins = cal_origins + eval_origins
    year_of_origin = ["calibration"] * len(cal_origins) + ["evaluation"] * len(eval_origins)
    print(f"{len(seg):,} item-DCs, {len(cols)} weeks; origins: calibration {cols[cal_origins[0]].date()}.., "
          f"evaluation {cols[eval_origins[0]].date()}..")

    t0 = time.time()
    F_local = run_local(panel["Y"], origins)
    print(f"  local models: {time.time() - t0:.0f}s")
    t0 = time.time()
    F_lgb, importance = run_lightgbm(panel, cal, snap, static, origins)
    print(f"  LightGBM: {time.time() - t0:.0f}s")
    # Ablation: LightGBM without the planned target-week price (evaluation year only)
    t0 = time.time()
    F_abl, _ = run_lightgbm(panel, cal, snap, static, eval_origins, future_price=False)
    print(f"  LightGBM ablation (no future price): {time.time() - t0:.0f}s")
    F = np.concatenate([F_local, F_lgb[:, None, :, :]], axis=1)
    assert [*FM.LOCAL_MODELS, "lightgbm"] == MODELS

    bt = assemble(seg, cols, panel, F, origins, year_of_origin)
    abl = assemble(seg, cols, panel, F_abl[:, None, :, :], eval_origins, ["evaluation"] * len(eval_origins))
    seg["grp"] = selection_group(seg)
    bt["grp"] = seg["grp"].to_numpy()[bt["series"]]
    scale_cal = mase_scale(panel["Y"], cal_origins[0] + 1)
    scale_eval = mase_scale(panel["Y"], eval_origins[0] + 1)
    bt["mase_scale"] = np.where(bt["year"] == "calibration", scale_cal[bt["series"]], scale_eval[bt["series"]])
    con.register("bt", bt)

    met = metrics(con)
    sel = select_methods(met)
    sel_map = dict(zip(sel["grp"], sel["selected_model"]))

    # forecasts of the selected method per series (Phase 4 input)
    bt["selected_model"] = bt["grp"].map(sel_map)
    selected = bt[bt["model"] == bt["selected_model"]].copy()
    selected["model"] = pd.Categorical(["selected"] * len(selected), MODELS + ["selected"])
    con.register("selected_df", selected.drop(columns=["selected_model"]))
    bt_all = pd.concat([bt.drop(columns=["selected_model"]), selected.drop(columns=["selected_model"])],
                       ignore_index=True)
    con.unregister("bt")
    con.register("bt", bt_all)
    met = metrics(con)

    con.execute("""CREATE OR REPLACE TABLE forecast_backtest AS
        SELECT item_id, dc_id, grp, year, model, origin_week, target_week, h, forecast, actual, observed,
               censored_share FROM bt""")
    con.execute("CREATE OR REPLACE TABLE forecast_metrics AS SELECT * FROM met")
    con.register("sel_df", sel)
    con.execute("CREATE OR REPLACE TABLE forecast_selection AS SELECT * FROM sel_df")
    con.execute("""CREATE OR REPLACE TABLE forecast_selected AS
        SELECT item_id, dc_id, grp, year, origin_week, target_week, h, forecast, actual, observed, censored_share
        FROM bt WHERE model = 'selected'""")
    for t in ["forecast_backtest", "forecast_metrics", "forecast_selection", "forecast_selected"]:
        con.execute(f"COPY {t} TO '{(C.PROCESSED_DIR / f'{t}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")

    robust = con.execute("""
        SELECT model, sum(abs(forecast - observed)) / sum(observed) AS wape_vs_observed,
               sum(forecast - observed) / sum(observed) AS bias_vs_observed, count(*) AS forecasts
        FROM bt WHERE year = 'evaluation' AND censored_share = 0
        GROUP BY model""").df()
    lg = bt_all[(bt_all["model"] == "lightgbm") & (bt_all["year"] == "evaluation")][
        ["series", "target_week", "forecast", "actual"]]
    m = lg.merge(abl[["series", "target_week", "forecast"]].rename(columns={"forecast": "f_noprice"}),
                 on=["series", "target_week"])
    m["abc"] = seg["abc"].fillna("New").to_numpy()[m["series"]]
    rows = []
    for name, g in [("All", m)] + [(k, g) for k, g in m.groupby("abc")]:
        rows.append({"abc": name, "forecasts": len(g),
                     "wape_planned_price_pct": (g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum() * 100,
                     "wape_price_at_origin_pct": (g["f_noprice"] - g["actual"]).abs().sum() / g["actual"].sum() * 100})
    ablation = pd.DataFrame(rows)
    ablation["difference_pp"] = ablation["wape_price_at_origin_pct"] - ablation["wape_planned_price_pct"]
    by_h = con.execute("""
        SELECT model, h, sum(abs(forecast - actual)) / sum(actual) AS wape
        FROM bt WHERE year = 'evaluation' GROUP BY model, h""").df()

    write_report(met, sel, robust, by_h, importance, ablation, win, cols, cal_origins, eval_origins, len(seg))
    figures(met, sel)
    con.close()
    print(f"Done in {time.time() - t_start:.0f}s")


# ----------------------------------------------------------------------------- report
def _pivot(met, year, value, groups):
    t = (met[met.year == year].pivot_table(index="grp", columns="model", values=value)
         .reindex(index=groups, columns=MODELS + ["selected"]))
    return t


def write_report(met, sel, robust, by_h, importance, ablation, win, cols, cal_o, ev_o, n_series) -> None:
    lab = C.MODEL_LABELS | {"selected": "Selected by segment"}
    groups = [g for g in GROUP_ORDER if g in set(met.grp)] + ["All"]
    ev = met[(met.year == "evaluation") & (met.grp == "All")].set_index("model")
    ca = met[(met.year == "calibration") & (met.grp == "All")].set_index("model")
    overall = pd.DataFrame({
        "model": [lab[m] for m in MODELS + ["selected"]],
        "cal_wape_pct": [ca.loc[m, "wape"] * 100 for m in MODELS + ["selected"]],
        "eval_wape_pct": [ev.loc[m, "wape"] * 100 for m in MODELS + ["selected"]],
        "eval_bias_pct": [ev.loc[m, "bias"] * 100 for m in MODELS + ["selected"]],
        "eval_mase": [ev.loc[m, "mase"] for m in MODELS + ["selected"]],
        "eval_biased_series_pct": [ev.loc[m, "biased_share"] * 100 for m in MODELS + ["selected"]],
        "fva_vs_naive_pp": [(ev.loc["naive", "wape"] - ev.loc[m, "wape"]) * 100 for m in MODELS + ["selected"]],
        "fva_vs_ma8_pp": [(ev.loc["ma8", "wape"] - ev.loc[m, "wape"]) * 100 for m in MODELS + ["selected"]],
    })
    wape_ev = (_pivot(met, "evaluation", "wape", groups) * 100).round(1).reset_index()
    bias_ev = (_pivot(met, "evaluation", "bias", groups) * 100).round(1).reset_index()
    wape_ca = (_pivot(met, "calibration", "wape", groups) * 100).round(1).reset_index()

    ev_g = met[met.year == "evaluation"].set_index(["grp", "model"])
    sel_tbl = sel.copy()
    sel_tbl["grp"] = pd.Categorical(sel_tbl["grp"], groups, ordered=True)
    sel_tbl = sel_tbl.sort_values("grp")
    sel_out = pd.DataFrame({
        "segment": sel_tbl["grp"].astype(str),
        "series": sel_tbl["series"],
        "selected (calibration)": sel_tbl["selected_model"].map(lab),
        "cal WAPE %": sel_tbl["cal_wape_selected"] * 100,
        "cal best": sel_tbl["best_model"].map(lab),
        "eval WAPE % selected": [ev_g.loc[(g, m), "wape"] * 100 for g, m in zip(sel_tbl.grp.astype(str), sel_tbl.selected_model)],
        "eval WAPE % MA8": [ev_g.loc[(g, "ma8"), "wape"] * 100 for g in sel_tbl.grp.astype(str)],
        "eval best (hindsight)": [lab[ev_g.loc[g]["wape"].drop("selected", errors="ignore").idxmin()] for g in sel_tbl.grp.astype(str)],
        "eval WAPE % best": [ev_g.loc[g]["wape"].drop("selected", errors="ignore").min() * 100 for g in sel_tbl.grp.astype(str)],
    })
    hz = by_h.pivot_table(index="model", columns="h", values="wape").reindex(MODELS + ["selected"]) * 100
    hz.index = [lab[m] for m in hz.index]
    hz.columns = [f"h={c}" for c in hz.columns]
    hz = hz.reset_index().rename(columns={"index": "model"})
    rb = robust.set_index("model").reindex(MODELS + ["selected"]).reset_index()
    rb["model"] = rb["model"].map(lab)
    rb[["wape_vs_observed", "bias_vs_observed"]] *= 100
    imp = importance.head(12).copy()
    imp["gain_share"] *= 100

    pct = lambda cols_: {c: ".1f" for c in cols_}  # noqa: E731
    lines = [
        "# Forecast backtest profile (auto-generated)",
        "",
        f"_Generated by `scripts/04_forecast_backtest.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. "
        "Do not edit by hand._",
        "",
        f"Grain item x DC x week, {n_series:,} series; target = stockout-adjusted weekly demand. "
        f"Rolling origins every {C.ORIGIN_STEP} weeks, horizon 1–{H} weeks, every model refit at every origin. "
        f"Calibration year: {len(cal_o)} origins, targets {cols[cal_o[0] + 1].date()} to {cols[cal_o[-1] + H].date()}. "
        f"Evaluation year: {len(ev_o)} origins, targets {cols[ev_o[0] + 1].date()} to {cols[ev_o[-1] + H].date()}.",
        "",
        "WAPE = sum|forecast − actual| / sum actual. Bias = sum(forecast − actual) / sum actual. "
        "MASE = series MAE / in-sample one-step naive MAE (mean over series). "
        f"Biased series = share of series whose bias over the year exceeds ±{C.SERIES_BIAS_LIMIT:.0%} of their demand. "
        "FVA = WAPE reduction in percentage points.",
        "",
        "## All series",
        "",
        md_table(overall, pct(["cal_wape_pct", "eval_wape_pct", "eval_bias_pct", "eval_biased_series_pct",
                               "fva_vs_naive_pp", "fva_vs_ma8_pp"]) | {"eval_mase": ".2f"}),
        "",
        "## Method selection by segment (chosen on the calibration year, checked on the evaluation year)",
        "",
        f"Rule: among models within {C.FVA_TOLERANCE_PP:g} WAPE point of the best, with |bias| ≤ "
        f"{C.BIAS_LIMIT:.0%}, take the simplest (order: {', '.join(MODELS)}).",
        "",
        md_table(sel_out, pct(["cal WAPE %", "eval WAPE % selected", "eval WAPE % MA8", "eval WAPE % best"])),
        "",
        "## Evaluation-year WAPE % by segment and model",
        "",
        md_table(wape_ev.rename(columns={"grp": "segment"})),
        "",
        "## Evaluation-year bias % by segment and model",
        "",
        md_table(bias_ev.rename(columns={"grp": "segment"})),
        "",
        "## Calibration-year WAPE % by segment and model",
        "",
        md_table(wape_ca.rename(columns={"grp": "segment"})),
        "",
        "## Evaluation-year WAPE % by horizon",
        "",
        md_table(hz, pct([c for c in hz.columns if c.startswith("h=")])),
        "",
        "## Robustness: evaluation year, uncensored weeks only, against observed sales",
        "",
        md_table(rb, pct(["wape_vs_observed", "bias_vs_observed"])),
        "",
        "## Ablation: LightGBM with vs. without the planned target-week price (evaluation year)",
        "",
        "The main model assumes the price of the forecast week is known when forecasting (promotion "
        "calendar set 1–4 weeks ahead). The ablation refits LightGBM using only the price at the origin.",
        "",
        md_table(ablation, {"wape_planned_price_pct": ".1f", "wape_price_at_origin_pct": ".1f",
                            "difference_pp": "+.1f"}),
        "",
        "## LightGBM feature importance (mean gain share across origins, top 12)",
        "",
        md_table(imp, {"gain_share": ".1f"}),
        "",
    ]
    (C.DOCS_DIR / "forecast_profile.md").write_text("\n".join(lines))
    print(f"Wrote {C.DOCS_DIR / 'forecast_profile.md'}")


def figures(met, sel) -> None:
    import matplotlib.pyplot as plt
    import plot_style as P
    P.apply()
    lab = C.MODEL_LABELS | {"selected": "Selected by segment"}
    ev = met[met.year == "evaluation"]
    groups = [g for g in GROUP_ORDER if g in set(ev.grp) and g != "Inactive"] + ["All"]

    # 1) WAPE by segment: naive vs current (MA8) vs selected — dot plot
    w = ev.pivot_table(index="grp", columns="model", values="wape").reindex(groups) * 100
    n = ev[ev.model == "naive"].set_index("grp")["series"].reindex(groups)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(len(groups))[::-1]
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.hlines(y, w["selected"], w["ma8"], color=P.GRID, lw=3, zorder=1)
    series = [("naive", P.SERIES[2], "Naive (last week)"),
              ("ma8", P.SERIES[1], "Current: 8-week moving average"),
              ("selected", P.SERIES[0], "Selected method by segment")]
    for key, color, name in series:
        ax.scatter(w[key], y, s=60, color=color, edgecolor=P.SURFACE, linewidth=2, zorder=3, label=name)
    sel_map = dict(zip(sel["grp"], sel["selected_model"]))
    for yi, g in zip(y, groups):
        note = " (selected = current)" if sel_map.get(g) == "ma8" else ""
        ax.text(w.loc[g, "selected"] - 1.2, yi, f"{w.loc[g, 'selected']:.0f}%{note}", ha="right", va="center",
                fontsize=8.5, color=P.INK)
    ax.set_yticks(y, [f"{g}  ({int(n[g]):,})" for g in groups])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("WAPE, evaluation year (%) — lower is better")
    ax.set_xlim(0, np.nanmax(w[["naive", "ma8", "selected"]].to_numpy()) * 1.08)
    h_, l_ = ax.get_legend_handles_labels()
    ax.legend(h_[::-1], l_[::-1], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, handletextpad=0.3)
    sel_all = w.loc["All", "selected"]; ma_all = w.loc["All", "ma8"]
    P.header(fig, f"Segment-based method selection cuts forecast error from {ma_all:.0f}% to {sel_all:.0f}% WAPE",
             "Weekly item × DC forecasts, 1–4 weeks ahead; methods chosen on the prior year, scored on the evaluation year "
             "(series count in brackets)")
    P.footnote(fig)
    P.save(fig, "forecast_accuracy_by_segment.png")

    # 2) Forecast value added vs naive, all series
    a = ev[ev.grp == "All"].set_index("model")
    fva = ((a.loc["naive", "wape"] - a["wape"]) * 100).drop("naive").reindex(
        [m for m in MODELS + ["selected"] if m != "naive"]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [P.SERIES[0] if v >= 0 else P.SERIES[7] for v in fva.values]
    yy = np.arange(len(fva))
    ax.barh(yy, fva.values, height=0.55, color=colors)
    ax.axvline(0, color=P.AXIS, lw=1)
    for yi, v in zip(yy, fva.values):
        ax.text(v + (0.25 if v >= 0 else -0.25), yi, f"{v:+.1f}", ha="left" if v >= 0 else "right",
                va="center", fontsize=9, color=P.INK)
    ax.set_yticks(yy, [lab[m] for m in fva.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    lo, hi = fva.min(), fva.max()
    ax.set_xlim(min(lo * 1.25, -1), hi * 1.3)
    ax.set_xlabel("Forecast value added vs. naive: WAPE reduction (percentage points)")
    best = fva.idxmax()
    intermittent_trail = all(fva[m] < fva["ma8"] for m in ["croston", "sba", "tsb"])
    title = f"{lab[best]} adds the most value" + (
        "; intermittent-demand methods trail the current average" if intermittent_trail else "")
    P.header(fig, title,
             f"Evaluation year, all item-DCs; naive WAPE = {a.loc['naive', 'wape'] * 100:.1f}%")
    P.footnote(fig)
    P.save(fig, "forecast_value_added.png")


def figures_only() -> None:
    con = connect(read_only=True)
    met = con.execute("SELECT * FROM forecast_metrics").df()
    sel = con.execute("SELECT * FROM forecast_selection").df()
    con.close()
    figures(met, sel)


if __name__ == "__main__":
    import sys
    figures_only() if "--figures-only" in sys.argv else main()

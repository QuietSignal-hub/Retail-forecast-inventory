"""Inventory policy parameters and the day-by-day simulator (shared by 05, 06, 07).

Stocking point: item x DC (the DC's echelon: DC stock serving its stores).
Lead time from order to store shelf = supplier->DC (random per order) + fixed DC->store transfer.
Lost-sales retail setting: demand not met from on-hand stock that day is lost.

Policies
  current   weekly review, order up to CURRENT_WOC_WEEKS x 8-week moving average of
            SALES (the planner only sees sales, so stockouts depress future orders).
  csl_<x>   proposed (R, S): review every R weeks (economic order interval), order up to
            forecast demand over the protection period (R + lead time) + safety stock,
            safety stock = z(x) * sigma, sigma from calibration-year forecast errors and
            lead-time variability.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from common import windows

DAYS = 364
WEEKS = 52


@dataclass
class Settings:
    """Parameters that sensitivity cases may override (defaults from config)."""
    HOLDING_RATE: float = C.HOLDING_RATE
    ORDER_COST: float = C.ORDER_COST
    LEAD_TIME_SCALE: float = C.LEAD_TIME_SCALE
    CURRENT_WOC_WEEKS: float = C.CURRENT_WOC_WEEKS
    REVIEW_MODE: str = "cost"
    overrides: dict = field(default_factory=dict)

    @classmethod
    def with_overrides(cls, ov: dict | None = None) -> "Settings":
        s = cls(overrides=dict(ov or {}))
        for k, v in (ov or {}).items():
            setattr(s, k, v)
        return s


# ----------------------------------------------------------------------------- inputs
def load_inputs(con) -> dict:
    win = windows(con)
    seg = con.execute("SELECT * FROM segments ORDER BY dc_id, item_id").df()
    seg["group"] = seg["abc"].fillna("New")
    keys = seg[["item_id", "dc_id"]]
    starts = {"calibration": pd.Timestamp(win.seg_start), "evaluation": pd.Timestamp(win.eval_start)}

    price = con.execute(f"""
        SELECT item_id, dc_id,
               coalesce(avg(sell_price) FILTER (WHERE week_start <  DATE '{win.eval_start}'),
                        avg(sell_price)) AS price
        FROM fact_demand_weekly_dc_clean GROUP BY ALL""").df()
    seg = seg.merge(price, on=["item_id", "dc_id"], how="left")

    daily = con.execute("""SELECT item_id, dc_id, date, units_adj FROM fact_demand_daily_dc_clean""").df()
    daily["date"] = pd.to_datetime(daily["date"])
    weekly_obs = con.execute("""SELECT item_id, dc_id, week_start, units, units_adj
                                FROM fact_demand_weekly_dc_clean""").df()
    weekly_obs["week_start"] = pd.to_datetime(weekly_obs["week_start"])
    sources = {
        "selected": con.execute("""SELECT item_id, dc_id, year, origin_week, target_week, h, forecast, actual
                                   FROM forecast_selected""").df(),
        "ma8": con.execute("""SELECT item_id, dc_id, year, origin_week, target_week, h, forecast, actual
                              FROM forecast_backtest WHERE model = 'ma8'""").df(),
    }
    for f in sources.values():
        f["target_week"] = pd.to_datetime(f["target_week"])
        f["origin_week"] = pd.to_datetime(f["origin_week"])

    idx = pd.MultiIndex.from_frame(keys)
    out = {"seg": seg, "win": win, "starts": starts, "demand": {}, "fw": {src: {} for src in sources},
           "pre_sales": {}, "pre_demand": {},
           "errors": {src: f[f["year"] == "calibration"] for src, f in sources.items()}}
    for year, start in starts.items():
        days = pd.date_range(start, periods=DAYS)
        d = daily[(daily["date"] >= days[0]) & (daily["date"] <= days[-1])]
        out["demand"][year] = (d.pivot_table(index=["item_id", "dc_id"], columns="date", values="units_adj")
                               .reindex(index=idx, columns=days).fillna(0).to_numpy())
        # weekly forecasts by 4-week block: (n, 13, 4)
        for src, fc in sources.items():
            f = fc[fc["year"] == year].copy()
            f["week_no"] = ((f["target_week"] - start).dt.days // 7).astype(int)
            f = f[(f["week_no"] >= 0) & (f["week_no"] < WEEKS)]
            fw = np.full((len(seg), WEEKS // 4, 4), np.nan)
            rows = idx.get_indexer(pd.MultiIndex.from_frame(f[["item_id", "dc_id"]]))
            fw[rows, f["week_no"].to_numpy() // 4, f["h"].to_numpy() - 1] = f["forecast"].to_numpy()
            out["fw"][src][year] = fw
        # sales / cleaned demand in the 8 weeks before the year (current rule's starting history)
        pre_weeks = pd.date_range(start - pd.Timedelta(weeks=8), periods=8, freq="7D")
        pw = weekly_obs[weekly_obs["week_start"].isin(pre_weeks)]
        for key, col in [("pre_sales", "units"), ("pre_demand", "units_adj")]:
            out[key][year] = (pw.pivot_table(index=["item_id", "dc_id"], columns="week_start", values=col)
                              .reindex(index=idx, columns=pre_weeks).to_numpy())
    return out


# ----------------------------------------------------------------------------- parameters
def error_profile(inp, source: str = "selected") -> tuple[pd.Series, pd.DataFrame]:
    """sigma1 per series (RMSE of weekly errors, calibration year) and the growth of
    cumulative-error RMSE with horizon k=1..4 per group (relative to k=1)."""
    seg, e = inp["seg"], inp["errors"][source].copy()
    e["err"] = e["forecast"] - e["actual"]
    sig1 = e.groupby(["item_id", "dc_id"])["err"].apply(lambda x: float(np.sqrt(np.mean(x ** 2))))
    e = e.sort_values(["item_id", "dc_id", "origin_week", "h"])
    e["cum_err"] = e.groupby(["item_id", "dc_id", "origin_week"])["err"].cumsum()
    e = e.join(sig1.rename("sig1"), on=["item_id", "dc_id"])
    e = e[e["sig1"] > 0]
    e["z"] = e["cum_err"] / e["sig1"]
    e = e.merge(seg[["item_id", "dc_id", "group"]], on=["item_id", "dc_id"])
    r = e.groupby(["group", "h"])["z"].apply(lambda x: float(np.sqrt(np.mean(x ** 2)))).unstack()
    r = r.div(r[1], axis=0)        # r_1 = 1 by construction
    return sig1, r


def _r_of(k: np.ndarray, rk: np.ndarray) -> np.ndarray:
    """Cumulative-error multiplier for a protection period of k weeks (fractional)."""
    k = np.asarray(k, dtype=float)
    out = np.where(k <= 1, np.sqrt(np.clip(k, 0, None)), np.nan)
    for i in range(1, 4):                                   # linear between integer weeks 1..4
        m = (k > i) & (k <= i + 1)
        out = np.where(m, rk[:, i - 1] + (k - i) * (rk[:, i] - rk[:, i - 1]), out)
    return np.where(k > 4, rk[:, 3] * np.sqrt(k / 4), out)


def choose_review(seg: pd.DataFrame, rk_rows: np.ndarray, s: Settings) -> np.ndarray:
    """Review period (weeks) minimising annual ordering + cycle-stock + safety-stock holding cost."""
    z = norm.ppf(C.REVIEW_RULE_CSL)
    hc = s.HOLDING_RATE * seg["unit_cost"].to_numpy()
    costs = []
    for R in C.REVIEW_OPTIONS_WEEKS:
        prot = (R * 7 + seg["lt_mean"].to_numpy()) / 7
        sig = np.sqrt((seg["sigma_week"].to_numpy() * _r_of(prot, rk_rows)) ** 2
                      + seg["sigma_leadtime_p"].to_numpy() ** 2)
        costs.append(s.ORDER_COST * 52 / R + hc * (seg["weekly_demand"].to_numpy() * R / 2 + z * sig))
    best = np.asarray(C.REVIEW_OPTIONS_WEEKS)[np.nanargmin(np.nan_to_num(np.vstack(costs), nan=np.inf), axis=0)]
    return np.where(seg["weekly_demand"].to_numpy() > 0, best, max(C.REVIEW_OPTIONS_WEEKS))


def build_params(inp, s: Settings, source: str = "selected") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per item-DC policy parameters, plus the cumulative-error growth table rk."""
    seg = inp["seg"].copy()
    rng = np.random.default_rng(C.SEED)
    items = np.sort(seg["item_id"].unique())
    noise = pd.Series(rng.uniform(-C.MARGIN_NOISE, C.MARGIN_NOISE, len(items)), index=items)
    seg["margin_pct"] = seg["cat_id"].map(C.CATEGORY_MARGIN) + seg["item_id"].map(noise)

    # price fallback: first available forecast-year price is already in `price`; last resort = dept median
    seg["price"] = seg["price"].fillna(seg.groupby("dept_id")["price"].transform("median"))
    seg["unit_cost"] = seg["price"] * (1 - seg["margin_pct"])
    seg["unit_margin"] = seg["price"] * seg["margin_pct"]

    lt = seg["cat_id"].map(C.LEAD_TIME_DAYS)
    seg["lt_supplier_mean"] = lt.str[0] * s.LEAD_TIME_SCALE
    seg["lt_supplier_sd"] = lt.str[1] * s.LEAD_TIME_SCALE
    seg["lt_mean"] = seg["lt_supplier_mean"] + C.DC_TO_STORE_DAYS

    # annual demand for EOQ: segmentation-year mean, else the evaluation-year forecast level
    fw_eval = inp["fw"]["selected"]["evaluation"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fc_level = np.nanmean(fw_eval.reshape(len(seg), -1), axis=1)
    seg["weekly_demand"] = seg["mean_weekly"].where(seg["mean_weekly"] > 0, pd.Series(fc_level)).fillna(0)
    seg["review_weeks"] = 1
    seg["protection_days"] = seg["review_weeks"] * 7 + seg["lt_mean"]
    # forecast-error sigma over the protection period
    sig1, rk = error_profile(inp, source)
    seg = seg.join(sig1.rename("sigma_week"), on=["item_id", "dc_id"])
    rel = (seg["sigma_week"] / seg["weekly_demand"]).replace([np.inf], np.nan)
    rel_fallback = rel[seg["group"] == "New"].median()
    seg["sigma_week"] = seg["sigma_week"].fillna(rel_fallback * seg["weekly_demand"])
    rk_rows = rk.reindex(seg["group"]).fillna(rk.mean()).to_numpy()
    seg["r_protection"] = _r_of(seg["protection_days"].to_numpy() / 7, rk_rows)
    seg["sigma_forecast_p"] = seg["sigma_week"] * seg["r_protection"]
    seg["sigma_leadtime_p"] = seg["weekly_demand"] / 7 * seg["lt_supplier_sd"]
    seg["sigma_total"] = np.sqrt(seg["sigma_forecast_p"] ** 2 + seg["sigma_leadtime_p"] ** 2)
    seg["review_weeks"] = 1
    if s.REVIEW_MODE == "cost":
        seg["review_weeks"] = choose_review(seg, rk_rows, s)
        seg["protection_days"] = seg["review_weeks"] * 7 + seg["lt_mean"]
        seg["r_protection"] = _r_of(seg["protection_days"].to_numpy() / 7, rk_rows)
        seg["sigma_forecast_p"] = seg["sigma_week"] * seg["r_protection"]
        seg["sigma_total"] = np.sqrt(seg["sigma_forecast_p"] ** 2 + seg["sigma_leadtime_p"] ** 2)
    h_unit = s.HOLDING_RATE * seg["unit_cost"]
    with np.errstate(divide="ignore", invalid="ignore"):
        seg["eoq_units"] = np.sqrt(2 * seg["weekly_demand"] * 52 * s.ORDER_COST / h_unit)
        seg["eoq_weeks"] = seg["eoq_units"] / seg["weekly_demand"]
    for c in C.CSL_GRID:
        seg[f"ss_{c}"] = norm.ppf(c) * seg["sigma_total"]
    # newsvendor-style reference: lost margin vs. holding one unit for one review cycle
    seg["critical_ratio"] = seg["unit_margin"] / (
        seg["unit_margin"] + s.HOLDING_RATE * seg["unit_cost"] * seg["review_weeks"] / 52)
    return seg, rk


# ----------------------------------------------------------------------------- simulation
def _sbase(fw: np.ndarray, protection_days: np.ndarray) -> np.ndarray:
    """Forecast demand over the protection period at each weekly review: (n, 52).
    Weeks beyond the 4-week forecast horizon use the last (h=4) forecast."""
    n = fw.shape[0]
    P = protection_days / 7.0
    K = int(np.ceil(P.max())) + 1
    w_k = np.clip(P[:, None] - np.arange(K)[None, :], 0, 1)          # (n, K) weight of week k
    blk_nan = np.all(np.isnan(fw), axis=2)                             # (n, 13)
    fwz = np.nan_to_num(fw)
    out = np.zeros((n, WEEKS))
    for w in range(WEEKS):
        b, j = divmod(w, 4)
        idx = np.minimum(j + np.arange(K), 3)
        out[:, w] = (fwz[:, b, idx] * w_k).sum(axis=1)
        out[blk_nan[:, b], w] = np.nan
    return out


def simulate(inp, params: pd.DataFrame, year: str, s: Settings, csl_list=None,
             include_current: bool = True, source: str = "selected", current_on_demand: bool = False,
             current_label: str = "current") -> tuple[pd.DataFrame, np.ndarray]:
    """Replay `year` day by day for every item-DC and policy variant (vectorised).

    Returns per-row KPIs (row = item-DC x variant) and weekly receipts (rows x 52).
    """
    csl_list = C.CSL_GRID if csl_list is None else csl_list
    D = inp["demand"][year]
    n = D.shape[0]
    variants = ([current_label] if include_current else []) + [f"csl_{c}" for c in csl_list]
    V = len(variants)
    N = n * V
    item = np.tile(np.arange(n), V)
    var = np.repeat(np.arange(V), n)
    is_cur = (var == 0) if include_current else np.zeros(N, bool)

    R = np.where(is_cur, C.CURRENT_REVIEW_WEEKS, params["review_weeks"].to_numpy()[item]).astype(int)
    offset = item % R
    z = np.array([0.0] * (1 if include_current else 0) + [norm.ppf(c) for c in csl_list])
    SS = z[var] * params["sigma_total"].to_numpy()[item]
    Sbase = _sbase(inp["fw"][source][year], params["protection_days"].to_numpy())
    active = ~np.isnan(_sbase(inp["fw"]["selected"][year], params["protection_days"].to_numpy()))  # (n, 52)

    # lead times: common random numbers across variants; one draw per item-day
    rng = np.random.default_rng(C.SEED + (0 if year == "calibration" else 1))
    lt = np.rint(rng.normal(params["lt_supplier_mean"].to_numpy()[:, None],
                            params["lt_supplier_sd"].to_numpy()[:, None], size=(n, DAYS)))
    lt = (np.maximum(lt, C.LT_MIN_DAYS) + C.DC_TO_STORE_DAYS).astype(int)
    arr = np.zeros((N, DAYS + int(lt.max()) + 1), dtype=np.float64)

    pre = np.tile(inp["pre_demand" if current_on_demand else "pre_sales"][year], (V, 1))
    hist = np.concatenate([pre, np.zeros((N, WEEKS))], axis=1)        # weekly sales history (N, 8+52)
    cost = params["unit_cost"].to_numpy()[item]
    prot_weeks = params["protection_days"].to_numpy() / 7

    def order_up_to(w: int) -> np.ndarray:
        sb = Sbase[item, w]
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            ma8 = np.nanmean(hist[:, w: w + 8], axis=1)
            # no sales history yet (new item): the planner starts from the forecast level
            ma8 = np.where(np.isnan(ma8), sb / (prot_weeks[item]), ma8)
        s_cur = s.CURRENT_WOC_WEEKS * np.nan_to_num(ma8)
        s_new = np.where(np.isnan(sb), 0.0, sb + SS)
        return np.where(is_cur, s_cur, s_new)

    on_hand = order_up_to(0)
    pipe = np.zeros(N)
    rec_w = np.zeros((N, WEEKS))
    acc = {k: np.zeros(N) for k in ["demand", "filled", "lost", "inv_units", "inv_value", "orders",
                                    "stockout_days", "demand_days", "cycles", "cycle_stockouts", "order_units"]}
    so_flag = np.zeros(N, bool)
    rows = np.arange(N)
    W = C.SIM_WARMUP_DAYS
    for d in range(DAYS):
        w = d // 7
        a = arr[:, d]
        on_hand += a
        pipe -= a
        rec_w[:, w] += a
        if d % 7 == 0:
            rev = ((w + offset) % R) == 0
            if d >= W:
                acc["cycles"] += rev
                acc["cycle_stockouts"] += rev & so_flag
            so_flag &= ~rev
            Q = np.where(rev, np.maximum(0.0, order_up_to(w) - on_hand - pipe), 0.0)
            m = Q > 1e-9
            arr[rows[m], d + lt[item[m], d]] += Q[m]
            pipe += Q
            if d >= W:
                acc["orders"] += m
                acc["order_units"] += Q
        dem = D[item, d]
        filled = np.minimum(on_hand, dem)
        lost = dem - filled
        on_hand -= filled
        hist[:, 8 + w] += dem if current_on_demand else filled
        if d % 7 == 6:                       # weeks when the item was not ranged do not count as zero sales
            hist[~active[item, w], 8 + w] = np.nan
        so_flag |= lost > 1e-9
        if d >= W:
            acc["demand"] += dem
            acc["filled"] += filled
            acc["lost"] += lost
            acc["inv_units"] += on_hand
            acc["inv_value"] += on_hand * cost
            acc["stockout_days"] += lost > 1e-9
            acc["demand_days"] += dem > 0

    nd = DAYS - W
    out = pd.DataFrame({k: v for k, v in acc.items()})
    out["inv_units"] /= nd
    out["inv_value"] /= nd
    out.insert(0, "variant", np.asarray(variants)[var])
    out.insert(0, "dc_id", params["dc_id"].to_numpy()[item])
    out.insert(0, "item_id", params["item_id"].to_numpy()[item])
    out["year"] = year
    out["review_weeks"] = R
    # annualised costs
    ann = 365.0 / nd
    out["cogs_annual"] = out["filled"] * cost * ann
    out["holding_cost"] = out["inv_value"] * s.HOLDING_RATE
    out["ordering_cost"] = out["orders"] * s.ORDER_COST * ann
    out["lost_margin"] = out["lost"] * params["unit_margin"].to_numpy()[item] * ann
    out["total_cost"] = out["holding_cost"] + out["ordering_cost"] + out["lost_margin"]
    out["revenue_lost"] = out["lost"] * params["price"].to_numpy()[item] * ann
    return out, rec_w


def summarize(res: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = res.groupby(by, observed=True)
    t = g[["demand", "filled", "lost", "inv_value", "orders", "stockout_days", "demand_days", "cycles",
           "cycle_stockouts", "cogs_annual", "holding_cost", "ordering_cost", "lost_margin", "total_cost",
           "revenue_lost"]].sum()
    t["fill_rate"] = t["filled"] / t["demand"]
    t["cycle_service_level"] = 1 - t["cycle_stockouts"] / t["cycles"]
    t["turns"] = t["cogs_annual"] / t["inv_value"]
    t["days_of_supply"] = t["inv_value"] / (t["cogs_annual"] / 365)
    t["stockout_day_share"] = t["stockout_days"] / t["demand_days"]
    return t.reset_index()

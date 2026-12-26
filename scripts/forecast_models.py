"""Forecasting models for the rolling-origin backtest.

Panel convention: Y is a (series x weeks) array of stockout-adjusted weekly demand,
NaN where the item-DC was not active (before launch / out of assortment).
An origin o is the index of the last week of data the forecaster may use; it
forecasts weeks o+1 .. o+HORIZON. Local models see only the active (non-NaN)
history up to o.
"""
from __future__ import annotations

import warnings

import numpy as np

import config as C

H = C.HORIZON


# ----------------------------------------------------------------------------- local models
def _croston_family(hist: np.ndarray) -> tuple[float, float, float]:
    """Croston, SBA and TSB one-step forecasts after processing `hist` (flat)."""
    a, ta, tb = C.CROSTON_ALPHA, C.TSB_ALPHA, C.TSB_BETA
    z = p = None
    q = 0
    tz = td = None
    for i, y in enumerate(hist):
        q += 1
        if z is None:
            if y > 0:                       # initialise at the first non-zero demand
                z, p, q = y, float(i + 1), 0
                tz, td = y, 1.0 / (i + 1)
            continue
        if y > 0:
            z += a * (y - z)
            p += a * (q - p)
            q = 0
            tz += ta * (y - tz)
            td += tb * (1 - td)
        else:
            td += tb * (0 - td)
    if z is None:
        return 0.0, 0.0, 0.0
    cro = z / p
    return cro, cro * (1 - a / 2), td * tz


def _ets(hist: np.ndarray, damped: bool) -> np.ndarray | None:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if damped:
                m = ExponentialSmoothing(hist, trend="add", damped_trend=True,
                                         initialization_method="estimated").fit()
            else:
                m = SimpleExpSmoothing(hist, initialization_method="estimated").fit()
            f = np.asarray(m.forecast(H), dtype=float)
            return f if np.all(np.isfinite(f)) else None
        except Exception:  # noqa: BLE001 — any fitting failure falls back to the moving average
            return None


LOCAL_MODELS = ["naive", "seasonal_naive", "ma8", "ses", "croston", "sba", "tsb", "ets_damped"]


def local_forecasts(y: np.ndarray, origins: list[int]) -> np.ndarray:
    """Forecasts for one series: array (n_models, n_origins, H). NaN = no history."""
    out = np.full((len(LOCAL_MODELS), len(origins), H), np.nan)
    for j, o in enumerate(origins):
        hist = y[: o + 1]
        hist = hist[~np.isnan(hist)]
        if hist.size == 0:
            continue
        naive = hist[-1]
        ma = hist[-C.MA_WEEKS:].mean()
        sn = np.array([y[o + h - 52] if o + h - 52 >= 0 and not np.isnan(y[o + h - 52]) else naive
                       for h in range(1, H + 1)])
        cro, sba, tsb = _croston_family(hist)
        if hist.size >= C.MIN_FIT_WEEKS:
            ses = _ets(hist, damped=False)
            ets = _ets(hist, damped=True)
        else:
            ses = ets = None
        ses = ses if ses is not None else np.repeat(ma, H)
        ets = ets if ets is not None else ses
        out[:, j, :] = np.vstack([np.repeat(naive, H), sn, np.repeat(ma, H), ses,
                                  np.repeat(cro, H), np.repeat(sba, H), np.repeat(tsb, H), ets])
    return np.clip(out, 0, None)


def local_forecasts_chunk(args) -> np.ndarray:
    Y_chunk, origins = args
    return np.stack([local_forecasts(y, origins) for y in Y_chunk])


# ----------------------------------------------------------------------------- LightGBM features
FEATURES = (
    ["h", "lag0", "lag1", "lag2", "lag3", "lag4", "lag5", "lag6", "lag7",
     "ma4", "ma8", "ma13", "ma26", "ma52", "sd13", "zero_share13", "trend_4_13",
     "sn", "sn3", "yoy_level", "log_scale", "stores_active",
     "price_ratio13", "price_index52", "snap_days", "event_sporting", "event_cultural",
     "event_national", "event_religious", "weeks_to_xmas", "week_of_year", "month",
     "cat", "dept", "dc"]
)
CATEGORICAL = ["cat", "dept", "dc"]


def _nanmean(a, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanmedian(a, axis=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def features_at_origin(o: int, Y: np.ndarray, P: np.ndarray, S: np.ndarray, cal: dict,
                       static: dict, snap: np.ndarray,
                       future_price: bool = True) -> dict[int, dict[str, np.ndarray]]:
    """Feature columns (scaled by the series level) for every series at origin o, per horizon h.

    Y demand, P price, S active stores (series x weeks); cal: per-week calendar arrays;
    static: per-series codes; snap: (series x weeks) SNAP days in the DC's state.
    future_price=True assumes the planned price of the target week is known at the
    origin (promotion calendar); False uses the price at the origin (ablation).
    Returns {h: {feature: array, "scale": array, "target": array}}.
    """
    T = Y.shape[1]
    win = lambda k: Y[:, max(0, o - k + 1): o + 1]  # noqa: E731
    scale = _nanmean(win(13))
    s52 = _nanmean(win(52))
    scale = np.where(np.isnan(scale) | (scale <= 0), s52, scale)
    lag = {k: (Y[:, o - k] if o - k >= 0 else np.full(Y.shape[0], np.nan)) for k in range(8)}
    base = {
        **{f"lag{k}": lag[k] / scale for k in range(8)},
        "ma4": _nanmean(win(4)) / scale, "ma8": _nanmean(win(8)) / scale,
        "ma13": _nanmean(win(13)) / scale, "ma26": _nanmean(win(26)) / scale, "ma52": s52 / scale,
        "sd13": np.sqrt(_nanmean((win(13) - _nanmean(win(13))[:, None]) ** 2)) / scale,
        "zero_share13": _nanmean((win(13) == 0).astype(float) + np.where(np.isnan(win(13)), np.nan, 0)),
        "trend_4_13": _ratio(_nanmean(win(4)), _nanmean(win(13))),
        "log_scale": np.log1p(scale),
        "stores_active": S[:, o],
        "cat": static["cat"], "dept": static["dept"], "dc": static["dc"],
    }
    p_recent = _nanmean(P[:, max(0, o - 12): o + 1])
    p_median = _nanmedian(P[:, max(0, o - 51): o + 1])
    out = {}
    for h in range(1, H + 1):
        t = o + h
        f = dict(base)
        f["h"] = np.full(Y.shape[0], h, dtype=float)
        f["sn"] = (Y[:, t - 52] / scale) if t - 52 >= 0 else np.full(Y.shape[0], np.nan)
        f["sn3"] = _nanmean(Y[:, max(0, t - 53): t - 50]) / scale if t - 53 >= 0 else np.full(Y.shape[0], np.nan)
        f["yoy_level"] = (_nanmean(Y[:, max(0, o - 64): o - 51]) / scale) if o - 64 >= 0 else np.full(Y.shape[0], np.nan)
        if t < T:
            p_t = P[:, t] if future_price else P[:, o]
            f["price_ratio13"] = _ratio(p_t, p_recent)
            f["price_index52"] = _ratio(p_t, p_median)
            f["snap_days"] = snap[:, t]
            for k in ["event_sporting", "event_cultural", "event_national", "event_religious",
                      "weeks_to_xmas", "week_of_year", "month"]:
                f[k] = np.full(Y.shape[0], cal[k][t], dtype=float)
            f["target"] = _ratio(Y[:, t], scale)
        else:
            for k in ["price_ratio13", "price_index52", "snap_days", "event_sporting", "event_cultural",
                      "event_national", "event_religious", "weeks_to_xmas", "week_of_year", "month",
                      "target"]:
                f[k] = np.full(Y.shape[0], np.nan)
        f["scale"] = scale
        out[h] = f
    return out

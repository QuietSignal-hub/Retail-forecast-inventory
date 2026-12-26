"""Shared helpers: warehouse connection, time windows, markdown tables."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import pandas as pd

import config as C


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    if not C.WAREHOUSE.exists():
        raise SystemExit("Warehouse not found; run scripts/01_build_warehouse.py first.")
    return duckdb.connect(str(C.WAREHOUSE), read_only=read_only)


@dataclass(frozen=True)
class Windows:
    seg_start: date      # first week_start of the segmentation window
    seg_end: date        # last week_start of the segmentation window
    eval_start: date     # first week_start of the evaluation year
    eval_end: date       # last complete week_start in the history


def windows(con: duckdb.DuckDBPyConnection) -> Windows:
    wk = [r[0] for r in con.execute(
        "SELECT week_start FROM dim_week WHERE is_complete ORDER BY week_start").fetchall()]
    n_eval, n_seg = C.EVAL_WEEKS, C.SEGMENT_WEEKS
    if len(wk) < n_eval + n_seg:
        raise SystemExit("Not enough complete weeks for the configured windows.")
    return Windows(seg_start=wk[-(n_eval + n_seg)], seg_end=wk[-n_eval - 1],
                   eval_start=wk[-n_eval], eval_end=wk[-1])


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    """Render a DataFrame as a GitHub markdown table with optional per-column formats."""
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for c, v in zip(cols, row):
            if pd.isna(v):
                cells.append("–")
            elif c in fmt:
                cells.append(format(v, fmt[c]))
            elif isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer()) \
                    or type(v).__name__.startswith("int"):
                cells.append(f"{int(v):,}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)

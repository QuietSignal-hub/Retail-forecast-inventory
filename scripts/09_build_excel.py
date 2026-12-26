"""Phase 7a — Excel model for business users: excel/inventory_policy_model.xlsx.

Sheets (all calculations are live Excel formulas; values copied from the pipeline
are marked as data inputs with their source):
  README             purpose, colour legend, how to use
  Inputs             global assumptions, lead times / margins by category, CSL table (z, loss)
  SS_ROP_Calculator  one-item safety stock / order-up-to / reorder point / EOQ calculator,
                     reconciled to the pipeline's safety stock for the same item
  SKU_Data           40 representative item-DCs (stratified, seeded) with simulation options
  Scenarios          analytic (normal-loss) service / cost scenarios on the 40 SKUs
  Solver_Allocation  budget allocation with Excel Solver (200 binaries), mirrors the PuLP model;
                     pre-filled with the PuLP optimum and checked against it
  Frontier           efficient frontier from the pipeline with an Excel chart
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pulp
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName

import config as C
from common import connect

OUT = C.EXCEL_DIR / "inventory_policy_model.xlsx"
SOLVER_CSL = [0.85, 0.90, 0.95, 0.99, 0.995]          # 40 SKUs x 5 options = 200 Solver variables
SAMPLE = {"AX": 8, "AY": 4, "AZ": 2, "BX": 6, "BY": 4, "BZ": 2, "CX": 4, "CY": 5, "CZ": 2, "Intermittent/lumpy": 3}

FONT = "Arial"
BLUE, GREEN, BLACK = "0000FF", "008000", "000000"
F_IN = Font(name=FONT, color=BLUE)
F_LINK = Font(name=FONT, color=GREEN)
F_CALC = Font(name=FONT, color=BLACK)
F_BOLD = Font(name=FONT, bold=True)
F_TITLE = Font(name=FONT, bold=True, size=14)
F_NOTE = Font(name=FONT, italic=True, color="666666", size=9)
FILL_KEY = PatternFill("solid", start_color="FFFF00")
FILL_HEAD = PatternFill("solid", start_color="DDE7F5")
FILL_DEC = PatternFill("solid", start_color="E2F0D9")
THIN = Border(bottom=Side(style="thin", color="BBBBBB"))
PCT1, PCT2, USD, USD2, NUM, NUM1, NUM2 = "0.0%", "0.00%", "$#,##0;($#,##0);-", "$#,##0.00", "#,##0", "#,##0.0", "0.00"


def put(ws, ref, value, font=F_CALC, fmt=None, fill=None, bold=False, comment=None):
    c = ws[ref]
    c.value = value
    c.font = Font(name=FONT, color=font.color, bold=bold or font.bold, italic=font.italic, size=font.size)
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = fill
    if comment:
        c.comment = Comment(comment, "Harbor & Main model")
    return c


def header_row(ws, row, labels, col0=1):
    for j, lab in enumerate(labels):
        c = ws.cell(row=row, column=col0 + j, value=lab)
        c.font = F_BOLD
        c.fill = FILL_HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")


def widths(ws, w: dict):
    for col, width in w.items():
        ws.column_dimensions[col].width = width


# ----------------------------------------------------------------------------- data
def load(con):
    seg = con.execute("SELECT item_id, dc_id, cat_id, abc, xyz, sb_class, status FROM segments").df()
    g = seg["abc"].fillna("") + seg["xyz"].fillna("")
    g = g.where(~seg["sb_class"].isin(["intermittent", "lumpy"]), "Intermittent/lumpy")
    seg["segment"] = g.where(seg["status"] == "segmented", "New")
    params = con.execute("""SELECT item_id, dc_id, weekly_demand, sigma_week, r_protection, sigma_total,
                                   unit_cost, unit_margin, price, protection_days, "ss_0.95" AS ss95
                            FROM inventory_params""").df()
    sim = con.execute("""SELECT item_id, dc_id, policy, csl, demand, filled, inv_value FROM sim_results
                         WHERE year = 'calibration' AND policy IN ('current', 'proposed')""").df()
    frontier = con.execute("SELECT method, eval_inv, eval_fill FROM budget_frontier").df()
    cur = con.execute("""SELECT sum(filled) / sum(demand) AS fill, sum(inv_value) AS inv FROM sim_results
                         WHERE year = 'evaluation' AND policy = 'current'""").fetchone()
    return seg, params, sim, frontier, cur


def pick_sample(seg, params, sim) -> pd.DataFrame:
    dem = sim[(sim.policy == "current")].set_index(["item_id", "dc_id"])["demand"]
    pool = seg.merge(params, on=["item_id", "dc_id"])
    pool = pool[pool.set_index(["item_id", "dc_id"]).index.map(dem).to_numpy() > 0]
    rng = np.random.default_rng(C.SEED)
    parts = []
    for s, n in SAMPLE.items():
        cand = pool[pool["segment"] == s].sort_values(["dc_id", "item_id"])
        parts.append(cand.iloc[np.sort(rng.choice(len(cand), size=n, replace=False))])
    out = pd.concat(parts, ignore_index=True)
    out["sku"] = out["item_id"] + "@" + out["dc_id"]
    cur = sim[sim.policy == "current"].set_index(["item_id", "dc_id"])
    key = list(zip(out["item_id"], out["dc_id"]))
    out["cur_inv"] = cur.loc[key, "inv_value"].to_numpy()
    out["cur_filled"] = cur.loc[key, "filled"].to_numpy()
    out["demand"] = cur.loc[key, "demand"].to_numpy()
    prop = sim[sim.policy == "proposed"].set_index(["item_id", "dc_id", "csl"])
    for k, c in enumerate(SOLVER_CSL):
        kk = [(i, d, c) for i, d in key]
        out[f"inv_{k}"] = prop.loc[kk, "inv_value"].to_numpy()
        out[f"fill_{k}"] = prop.loc[kk, "filled"].to_numpy()
    return out


def pulp_reference(sample: pd.DataFrame, budget: float) -> tuple[np.ndarray, float]:
    n, K = len(sample), len(SOLVER_CSL)
    inv = sample[[f"inv_{k}" for k in range(K)]].to_numpy()
    fil = sample[[f"fill_{k}" for k in range(K)]].to_numpy()
    prob = pulp.LpProblem("excel_subset", pulp.LpMaximize)
    x = [[pulp.LpVariable(f"x_{i}_{k}", cat="Binary") for k in range(K)] for i in range(n)]
    prob += pulp.lpSum(fil[i, k] * x[i][k] for i in range(n) for k in range(K))
    prob += pulp.lpSum(inv[i, k] * x[i][k] for i in range(n) for k in range(K)) <= budget
    for i in range(n):
        prob += pulp.lpSum(x[i]) == 1
    prob.solve(pulp.HiGHS(msg=False, gapRel=1e-9))
    assert pulp.LpStatus[prob.status] == "Optimal"
    choice = np.array([int(np.argmax([v.varValue for v in row])) for row in x])
    return choice, float(pulp.value(prob.objective))


# ----------------------------------------------------------------------------- sheets
def sheet_readme(wb, n_sku):
    ws = wb.active
    ws.title = "README"
    rows = [
        (f"{C.COMPANY} — Inventory policy model", F_TITLE),
        ("Companion workbook to the forecasting & inventory optimisation project. Every calculation is a live formula.", F_CALC),
        ("", F_CALC),
        ("Colour legend", F_BOLD),
        ("Blue text = input you can change · Black = formula · Green = link to another sheet · Yellow fill = key assumption", F_CALC),
        ("Green fill (Solver_Allocation) = Solver decision cells (0/1)", F_CALC),
        ("", F_CALC),
        ("Sheets", F_BOLD),
        ("Inputs — global assumptions (holding cost, order cost, lead times, margins) and the service-level table (z, loss function).", F_CALC),
        ("SS_ROP_Calculator — safety stock, order-up-to level, reorder point and EOQ for one item. Pre-filled with a real item; the check cell reconciles to the Python pipeline.", F_CALC),
        (f"SKU_Data — {n_sku} representative item-DCs (stratified by segment, fixed seed) with forecast-error statistics and simulated service options.", F_CALC),
        ("Scenarios — compare service targets and cost assumptions on the sample using the analytic normal-loss model.", F_CALC),
        ("Solver_Allocation — choose one service level per SKU to maximise units filled within an inventory budget (same model as the PuLP optimisation).", F_CALC),
        ("Frontier — the efficient frontier (fill rate vs. inventory) from the full pipeline.", F_CALC),
        ("", F_CALC),
        ("How to run Solver", F_BOLD),
        ("1. Data → Solver (enable the Solver add-in if needed). The model is pre-loaded; if not: objective Solver_Allocation!$B$11 (Max),", F_CALC),
        ("   changing cells $C$23:$G$62, constraints $H$23:$H$62 = 1, $B$9 <= $B$8, $C$23:$G$62 binary; method Simplex LP.", F_CALC),
        ("2. Change the budget in Solver_Allocation!B8 and re-solve. The sheet opens with the PuLP optimum for the default budget.", F_CALC),
        ("", F_CALC),
        ("Data and assumptions", F_BOLD),
        ("Demand: M5 Forecasting - Accuracy (Walmart) unit sales, Kaggle, presented as the fictional retailer Harbor & Main.", F_CALC),
        ("SYNTHETIC: unit costs, margins, lead times, holding and order costs (see docs/assumptions.md in the repository).", F_CALC),
        ("Simulation options (SKU_Data) come from the day-by-day simulation of the calibration year (scripts/06_simulation.py).", F_CALC),
        ("Rebuild this file with: .venv/bin/python scripts/09_build_excel.py", F_NOTE),
    ]
    for i, (text, font) in enumerate(rows, start=1):
        put(ws, f"A{i}", text, font)
    widths(ws, {"A": 140})


def sheet_inputs(wb):
    ws = wb.create_sheet("Inputs")
    put(ws, "A1", "Inputs and assumptions", F_TITLE)
    put(ws, "A2", "Blue cells are inputs; yellow cells are the key synthetic assumptions behind every cost figure.", F_NOTE)
    header_row(ws, 3, ["Global assumption", "Value", "Note"])
    g = [
        (4, "Holding cost rate (per year, % of unit cost)", C.HOLDING_RATE, PCT1, True, "Synthetic. Sensitivity 15%–35%."),
        (5, "Order cost per order line ($)", C.ORDER_COST, USD2, True, "Synthetic. Marginal cost of an automated PO line + receiving. Sensitivity $1–$5."),
        (6, "DC → store transfer time (days)", C.DC_TO_STORE_DAYS, "0", False, "Synthetic. Added to every supplier lead time."),
        (7, "Fill-rate target", C.SERVICE_TARGET_FILL, PCT1, True, "VP's stated target (business assumption)."),
        (8, "Weeks per year", 52, "0", False, "Calendar constant."),
    ]
    for r, lab, v, fmt, key, note in g:
        put(ws, f"A{r}", lab)
        put(ws, f"B{r}", v, F_IN, fmt, FILL_KEY if key else None)
        put(ws, f"C{r}", note, F_NOTE)
    header_row(ws, 10, ["Category", "Lead time mean (days)", "Lead time SD (days)", "Gross margin"])
    for r, cat in enumerate(["FOODS", "HOUSEHOLD", "HOBBIES"], start=11):
        put(ws, f"A{r}", cat)
        put(ws, f"B{r}", C.LEAD_TIME_DAYS[cat][0], F_IN, "0.0", FILL_KEY)
        put(ws, f"C{r}", C.LEAD_TIME_DAYS[cat][1], F_IN, "0.0", FILL_KEY)
        put(ws, f"D{r}", C.CATEGORY_MARGIN[cat], F_IN, PCT1, FILL_KEY)
    put(ws, "E10", "Note", F_BOLD, fill=FILL_HEAD)
    put(ws, "E11", "Synthetic supplier → DC lead times; margins exclude ±5 pp item noise used in the pipeline.", F_NOTE)

    header_row(ws, 15, ["Cycle service level (CSL)", "z = NORMSINV(CSL)", "Normal loss L(z)", "Note"])
    for r, c in enumerate(C.CSL_GRID, start=16):
        put(ws, f"A{r}", c, F_IN, "0.0%")
        put(ws, f"B{r}", f"=NORMSINV(A{r})", fmt=NUM2)
        put(ws, f"C{r}", f"=EXP(-(B{r}^2)/2)/SQRT(2*PI())-B{r}*(1-NORMSDIST(B{r}))", fmt="0.0000")
    put(ws, "D16", "L(z) = expected shortage per cycle in units of sigma: phi(z) − z·(1 − Phi(z)).", F_NOTE)
    widths(ws, {"A": 44, "B": 20, "C": 20, "D": 16, "E": 80})
    return ws


def sheet_calculator(wb, ex):
    ws = wb.create_sheet("SS_ROP_Calculator")
    put(ws, "A1", "Safety stock & reorder point calculator (one item)", F_TITLE)
    put(ws, "A2", f"Pre-filled with item {ex.item_id} at {ex.dc_id} ({ex.segment}); change any blue input.", F_NOTE)
    header_row(ws, 3, ["Input", "Value", "Source / note"])
    inputs = [
        (4, "Item", ex.sku, None, "Example item from the representative sample."),
        (5, "Category", ex.cat_id, None, "FOODS, HOUSEHOLD or HOBBIES (drives lead time)."),
        (6, "Weekly demand forecast (units)", float(ex.weekly_demand), NUM1, "Pipeline: segmentation-year mean weekly demand."),
        (7, "Weekly forecast error RMSE (units)", float(ex.sigma_week), NUM1, "Pipeline: calibration-year forecast errors (Phase 3)."),
        (8, "Review period R (weeks)", 1, "0", "Recommended policy reviews weekly."),
        (9, "Target cycle service level", 0.95, PCT1, "Try 85%–99.5%."),
        (10, "Unit cost ($)", float(ex.unit_cost), USD2, "Synthetic: price × (1 − margin)."),
        (11, "Unit price ($)", float(ex.price), USD2, "Pipeline: average shelf price (M5)."),
        (12, "Error growth factor r over the protection period", float(ex.r_protection), NUM2,
         "Pipeline: observed growth of cumulative forecast error; =SQRT(B19/7) would be the square-root rule."),
    ]
    for r, lab, v, fmt, note in inputs:
        put(ws, f"A{r}", lab)
        put(ws, f"B{r}", v, F_IN, fmt, FILL_KEY if r in (7, 9) else None)
        put(ws, f"C{r}", note, F_NOTE)
    header_row(ws, 14, ["Calculation", "Value", "Formula logic"])
    calc = [
        (15, "Supplier lead time mean (days)", "=INDEX(Inputs!$B$11:$B$13,MATCH(B5,Inputs!$A$11:$A$13,0))", "0.0", "Lookup by category", F_LINK),
        (16, "Supplier lead time SD (days)", "=INDEX(Inputs!$C$11:$C$13,MATCH(B5,Inputs!$A$11:$A$13,0))", "0.0", "Lookup by category", F_LINK),
        (17, "Total lead time incl. DC → store (days)", "=B15+Inputs!$B$6", "0.0", "Supplier + transfer", F_CALC),
        (18, "Daily demand (units)", "=B6/7", NUM2, "Weekly / 7", F_CALC),
        (19, "Protection period (days)", "=B8*7+B17", "0.0", "Review period + lead time", F_CALC),
        (20, "Sigma: forecast error over protection period", "=B7*B12", NUM1, "RMSE × growth factor", F_CALC),
        (21, "Sigma: lead-time variability", "=B18*B16", NUM1, "Daily demand × LT SD", F_CALC),
        (22, "Combined sigma (units)", "=SQRT(B20^2+B21^2)", NUM1, "Independent sources", F_CALC),
        (23, "z for target CSL", "=NORMSINV(B9)", NUM2, "Standard normal quantile", F_CALC),
        (24, "Safety stock (units)", "=B23*B22", NUM1, "z × sigma", F_CALC),
        (25, "Order-up-to level S (units)", "=B18*B19+B24", NUM1, "Demand over protection period + SS", F_CALC),
        (26, "Reorder point s, continuous review (units)", "=B18*B17+B23*SQRT((B7*SQRT(B17/7))^2+B21^2)", NUM1,
         "Lead-time demand + z × sigma over lead time (square-root rule)", F_CALC),
        (27, "Average inventory (units)", "=B24+B6*B8/2", NUM1, "SS + half a review period of demand", F_CALC),
        (28, "Average inventory value ($)", "=B27*B10", USD2, "Units × unit cost", F_CALC),
        (29, "Annual holding cost ($)", "=B28*Inputs!$B$4", USD2, "Value × holding rate", F_CALC),
        (30, "EOQ (units)", "=SQRT(2*B6*Inputs!$B$8*Inputs!$B$5/(Inputs!$B$4*B10))", NUM1, "sqrt(2DK / hc)", F_CALC),
        (31, "EOQ in weeks of demand", "=IF(B6>0,B30/B6,0)", NUM1, "Economic order interval", F_CALC),
        (32, "Expected shortage per cycle (units)", "=B22*(EXP(-(B23^2)/2)/SQRT(2*PI())-B23*(1-NORMSDIST(B23)))", NUM2, "sigma × L(z)", F_CALC),
        (33, "Expected fill rate (analytic)", "=IF(B6*B8>0,1-B32/(B6*B8),0)", PCT2, "1 − shortage / demand per cycle", F_CALC),
        (34, "Cost-optimal CSL (critical ratio)", "=(B11-B10)/((B11-B10)+Inputs!$B$4*B10*B8/Inputs!$B$8)", PCT2,
         "Lost margin vs. holding a unit for one review period", F_CALC),
    ]
    for r, lab, f, fmt, note, font in calc:
        put(ws, f"A{r}", lab)
        put(ws, f"B{r}", f, font, fmt)
        put(ws, f"C{r}", note, F_NOTE)
    put(ws, "A36", "Reconciliation with the Python pipeline", F_BOLD)
    put(ws, "A37", "Pipeline safety stock at 95% CSL (units)")
    put(ws, "B37", float(ex.ss95), F_IN, NUM1, comment="Value from data/processed/inventory_params.parquet (ss_0.95).")
    put(ws, "A38", "Difference vs. B24 when B9 = 95% (should be ~0)")
    put(ws, "B38", "=IF(ABS(B9-0.95)<0.000001,B24-B37,\"set B9 to 95%\")", fmt=NUM2)

    header_row(ws, 40, ["Service level option", "Safety stock (units)", "Avg inventory value ($)", "Expected fill rate"])
    for r, c in enumerate(C.CSL_GRID, start=41):
        put(ws, f"A{r}", c, F_IN, "0.0%")
        put(ws, f"B{r}", f"=NORMSINV(A{r})*$B$22", fmt=NUM1)
        put(ws, f"C{r}", f"=(B{r}+$B$6*$B$8/2)*$B$10", fmt=USD2)
        put(ws, f"D{r}", f"=IF($B$6*$B$8>0,1-$B$22*(EXP(-(NORMSINV(A{r})^2)/2)/SQRT(2*PI())-NORMSINV(A{r})*(1-A{r}))/($B$6*$B$8),0)",
            fmt=PCT2)
    widths(ws, {"A": 46, "B": 22, "C": 70, "D": 20})


SKU_COLS = ["SKU", "Item", "DC", "Category", "ABC", "XYZ", "Segment", "Weekly demand (units)",
            "Weekly error RMSE (units)", "Error growth r", "LT SD (days)", "Combined sigma (units)",
            "Pipeline sigma (units)", "Check (should be ~0)", "Unit cost ($)", "Unit margin ($)", "Price ($)",
            "Current rule: avg inventory ($)", "Current rule: units filled", "Demand (units, sim year)"]


def sheet_sku(wb, s: pd.DataFrame):
    ws = wb.create_sheet("SKU_Data")
    put(ws, "A1", "Representative SKUs (item × DC) — inputs for Scenarios and Solver_Allocation", F_TITLE)
    put(ws, "A2", "Stratified sample by segment (fixed seed). Blue = data copied from the pipeline (calibration year); "
                  "black = formula. Inventory and fill options come from the day-by-day simulation.", F_NOTE)
    opt_cols = [f"Inventory ($) @ {c:.1%}" for c in SOLVER_CSL] + [f"Units filled @ {c:.1%}" for c in SOLVER_CSL]
    header_row(ws, 3, SKU_COLS + opt_cols)
    ws.row_dimensions[3].height = 45
    for i, r in enumerate(s.itertuples(), start=4):
        vals = [r.sku, r.item_id, r.dc_id, r.cat_id, r.abc, r.xyz, r.segment]
        for j, v in enumerate(vals, start=1):
            put(ws, f"{get_column_letter(j)}{i}", v, F_IN)
        put(ws, f"H{i}", float(r.weekly_demand), F_IN, NUM1)
        put(ws, f"I{i}", float(r.sigma_week), F_IN, NUM1)
        put(ws, f"J{i}", float(r.r_protection), F_IN, NUM2)
        put(ws, f"K{i}", f"=INDEX(Inputs!$C$11:$C$13,MATCH(D{i},Inputs!$A$11:$A$13,0))", F_LINK, "0.0")
        put(ws, f"L{i}", f"=SQRT((I{i}*J{i})^2+(H{i}/7*K{i})^2)", fmt=NUM1)
        put(ws, f"M{i}", float(r.sigma_total), F_IN, NUM1)
        put(ws, f"N{i}", f"=L{i}-M{i}", fmt=NUM2)
        put(ws, f"O{i}", float(r.unit_cost), F_IN, USD2)
        put(ws, f"P{i}", float(r.unit_margin), F_IN, USD2)
        put(ws, f"Q{i}", float(r.price), F_IN, USD2)
        put(ws, f"R{i}", float(r.cur_inv), F_IN, USD2)
        put(ws, f"S{i}", float(r.cur_filled), F_IN, NUM)
        put(ws, f"T{i}", float(r.demand), F_IN, NUM)
        for k in range(len(SOLVER_CSL)):
            put(ws, f"{get_column_letter(21 + k)}{i}", float(getattr(r, f"inv_{k}")), F_IN, USD2)
            put(ws, f"{get_column_letter(26 + k)}{i}", float(getattr(r, f"fill_{k}")), F_IN, NUM)
    last = 3 + len(s)
    put(ws, f"A{last + 1}", "Total", F_BOLD)
    for col in ["H", "R", "S", "T"] + [get_column_letter(c) for c in range(21, 31)]:
        fmt = USD if col in ["R"] + [get_column_letter(c) for c in range(21, 26)] else NUM
        put(ws, f"{col}{last + 1}", f"=SUM({col}4:{col}{last})", fmt=fmt, bold=True)
    widths(ws, {"A": 26, "B": 18, "C": 8, "D": 12, "E": 6, "F": 6, "G": 18} |
           {get_column_letter(c): 14 for c in range(8, 31)})
    ws.freeze_panes = "B4"
    return last


def sheet_scenarios(wb, last):
    ws = wb.create_sheet("Scenarios")
    rng = lambda col: f"SKU_Data!${col}$4:${col}${last}"  # noqa: E731
    put(ws, "A1", "Scenario comparison (analytic model on the representative SKUs)", F_TITLE)
    put(ws, "A2", "Weekly (R, S) policy, normal approximation of forecast error over the protection period. Change blue inputs; "
                  "the simulation in the pipeline is the authoritative result, this sheet shows the mechanics.", F_NOTE)
    scen = [("Base (recommended)", 0.995, 0.99, 0.99, C.HOLDING_RATE, C.ORDER_COST),
            ("Lean service", 0.95, 0.90, 0.85, C.HOLDING_RATE, C.ORDER_COST),
            ("Uniform 95%", 0.95, 0.95, 0.95, C.HOLDING_RATE, C.ORDER_COST),
            ("Base, holding 15%", 0.995, 0.99, 0.99, 0.15, C.ORDER_COST),
            ("Base, holding 35%", 0.995, 0.99, 0.99, 0.35, C.ORDER_COST)]
    header_row(ws, 4, ["Item"] + [s[0] for s in scen])
    ws.row_dimensions[4].height = 30
    labels = {5: ("CSL target — A items", PCT1), 6: ("CSL target — B items", PCT1), 7: ("CSL target — C items", PCT1),
              8: ("Holding cost rate", PCT1), 9: ("Order cost per line ($)", USD2), 10: ("Review period (weeks)", "0")}
    for r, (lab, fmt) in labels.items():
        put(ws, f"A{r}", lab)
    for j, (name, a, b, c, h, k) in enumerate(scen):
        col = get_column_letter(2 + j)
        for r, v in zip([5, 6, 7, 8, 9, 10], [a, b, c, h, k, 1]):
            put(ws, f"{col}{r}", v, F_IN, labels[r][1], FILL_KEY if r <= 7 else None)
        f = {
            12: f"=NORMSINV({col}5)", 13: f"=NORMSINV({col}6)", 14: f"=NORMSINV({col}7)",
            15: f"=EXP(-({col}12^2)/2)/SQRT(2*PI())-{col}12*(1-NORMSDIST({col}12))",
            16: f"=EXP(-({col}13^2)/2)/SQRT(2*PI())-{col}13*(1-NORMSDIST({col}13))",
            17: f"=EXP(-({col}14^2)/2)/SQRT(2*PI())-{col}14*(1-NORMSDIST({col}14))",
            19: (f"={col}12*SUMPRODUCT(({rng('E')}=\"A\")*{rng('L')}*{rng('O')})"
                 f"+{col}13*SUMPRODUCT(({rng('E')}=\"B\")*{rng('L')}*{rng('O')})"
                 f"+{col}14*SUMPRODUCT(({rng('E')}=\"C\")*{rng('L')}*{rng('O')})"),
            20: f"=SUMPRODUCT({rng('H')},{rng('O')})*{col}10/2",
            21: f"={col}19+{col}20",
            22: f"={col}21*{col}8",
            23: f"=COUNTA({rng('A')})*Inputs!$B$8/{col}10*{col}9",
            24: (f"=Inputs!$B$8/{col}10*({col}15*SUMPRODUCT(({rng('E')}=\"A\")*{rng('L')})"
                 f"+{col}16*SUMPRODUCT(({rng('E')}=\"B\")*{rng('L')})"
                 f"+{col}17*SUMPRODUCT(({rng('E')}=\"C\")*{rng('L')}))"),
            25: (f"=Inputs!$B$8/{col}10*({col}15*SUMPRODUCT(({rng('E')}=\"A\")*{rng('L')}*{rng('P')})"
                 f"+{col}16*SUMPRODUCT(({rng('E')}=\"B\")*{rng('L')}*{rng('P')})"
                 f"+{col}17*SUMPRODUCT(({rng('E')}=\"C\")*{rng('L')}*{rng('P')}))"),
            26: f"=SUM({rng('H')})*Inputs!$B$8",
            27: f"=IF({col}26>0,1-{col}24/{col}26,0)",
            28: f"={col}22+{col}23+{col}25",
            29: f"=IF($B$21>0,{col}21/$B$21-1,0)",
            30: f"=IF($B$28>0,{col}28/$B$28-1,0)",
        }
        fmts = {12: NUM2, 13: NUM2, 14: NUM2, 15: "0.0000", 16: "0.0000", 17: "0.0000", 19: USD, 20: USD, 21: USD,
                22: USD, 23: USD, 24: NUM, 25: USD, 26: NUM, 27: PCT2, 28: USD, 29: "+0.0%;-0.0%;0.0%",
                30: "+0.0%;-0.0%;0.0%"}
        for r, formula in f.items():
            put(ws, f"{col}{r}", formula, F_LINK if "SKU_Data" in formula or "Inputs" in formula else F_CALC, fmts[r],
                bold=r in (21, 27, 28))
    out_labels = {11: "Calculations", 12: "z — A", 13: "z — B", 14: "z — C", 15: "Loss L(z) — A", 16: "Loss L(z) — B",
                  17: "Loss L(z) — C", 18: "Results (annual)", 19: "Safety stock value ($)", 20: "Cycle stock value ($)",
                  21: "Average inventory ($)", 22: "Holding cost ($/yr)", 23: "Ordering cost ($/yr)",
                  24: "Expected lost units (/yr)", 25: "Lost margin ($/yr)", 26: "Annual demand (units)",
                  27: "Expected fill rate", 28: "Total cost ($/yr)", 29: "Inventory vs. Base", 30: "Total cost vs. Base"}
    for r, lab in out_labels.items():
        put(ws, f"A{r}", lab, F_BOLD if r in (11, 18) else F_CALC)
    widths(ws, {"A": 32} | {get_column_letter(c): 19 for c in range(2, 7)})


def sheet_solver(wb, s: pd.DataFrame, last: int, choice: np.ndarray, obj: float, budget: float):
    ws = wb.create_sheet("Solver_Allocation")
    n, K = len(s), len(SOLVER_CSL)
    first, lastr = 23, 22 + n
    put(ws, "A1", "Inventory budget allocation — Excel Solver (mirrors the PuLP model)", F_TITLE)
    notes = [
        "Choose one service level per SKU (binary x) to MAXIMISE units filled subject to total inventory ≤ budget.",
        "Options (inventory $, units filled) per SKU and service level come from the day-by-day simulation (SKU_Data).",
        "Opens with the PuLP optimum for the default budget. To re-solve: Data → Solver → Solve (Simplex LP).",
        "Manual setup if needed: objective $B$11 Max; changing $C$23:$G$62; constraints $H$23:$H$62 = 1, $B$9 <= $B$8, "
        "$C$23:$G$62 binary.",
    ]
    for i, t in enumerate(notes, start=2):
        put(ws, f"A{i}", t, F_NOTE)
    put(ws, "A8", "Inventory budget ($)", F_BOLD)
    put(ws, "B8", round(budget, 2), F_IN, USD, FILL_KEY,
        comment="Default = what today's rule holds on these SKUs in the calibration-year simulation (equal-budget case).")
    rows = [
        (9, "Inventory used ($)", f"=SUM(J{first}:J{lastr})", USD, F_CALC),
        (10, "Budget slack ($)", "=B8-B9", USD, F_CALC),
        (11, "OBJECTIVE: units filled", f"=SUM(K{first}:K{lastr})", NUM, F_CALC),
        (12, "Demand (units)", f"=SKU_Data!T{last + 1}", NUM, F_LINK),
        (13, "Fill rate", "=IF(B12>0,B11/B12,0)", PCT2, F_CALC),
        (15, "PuLP optimum: units filled", round(obj, 4), NUM, F_IN),
        (16, "Difference vs. PuLP (should be ~0 at default budget)", "=B11-B15", NUM2, F_CALC),
        (18, "Today's rule on these SKUs: inventory ($)", f"=SKU_Data!R{last + 1}", USD, F_LINK),
        (19, "Today's rule on these SKUs: fill rate", f"=SKU_Data!S{last + 1}/SKU_Data!T{last + 1}", PCT2, F_LINK),
        (20, "Fill-rate gain vs. today (points)", "=(B13-B19)*100", "+0.00;-0.00;0.00", F_CALC),
    ]
    for r, lab, v, fmt, font in rows:
        put(ws, f"A{r}", lab, F_BOLD if r == 11 else F_CALC)
        put(ws, f"B{r}", v, font, fmt, bold=r in (11, 13))
    ws["B15"].comment = Comment("Same model solved with PuLP + HiGHS in scripts/09_build_excel.py.", "Harbor & Main model")

    header_row(ws, 21, ["SKU", "ABC"] + [f"x @ {c:.1%}" for c in SOLVER_CSL] +
               ["Sum of x (=1)", "Chosen CSL", "Inventory ($)", "Units filled", "PuLP CSL", "Matches PuLP"])
    put(ws, "A22", "Service-level option →", F_NOTE)
    for k, c in enumerate(SOLVER_CSL):
        put(ws, f"{get_column_letter(3 + k)}22", c, F_IN, "0.0%")
    for i in range(n):
        r, sr = first + i, 4 + i
        put(ws, f"A{r}", f"=SKU_Data!A{sr}", F_LINK)
        put(ws, f"B{r}", f"=SKU_Data!E{sr}", F_LINK)
        for k in range(K):
            put(ws, f"{get_column_letter(3 + k)}{r}", int(choice[i] == k), F_IN, "0", FILL_DEC)
        put(ws, f"H{r}", f"=SUM(C{r}:G{r})", fmt="0")
        put(ws, f"I{r}", f"=SUMPRODUCT(C{r}:G{r},$C$22:$G$22)", fmt="0.0%")
        put(ws, f"J{r}", f"=SUMPRODUCT(C{r}:G{r},SKU_Data!U{sr}:Y{sr})", F_LINK, USD2)
        put(ws, f"K{r}", f"=SUMPRODUCT(C{r}:G{r},SKU_Data!Z{sr}:AD{sr})", F_LINK, NUM)
        put(ws, f"L{r}", SOLVER_CSL[choice[i]], F_IN, "0.0%")
        put(ws, f"M{r}", f"=IF(ABS(I{r}-L{r})<0.000001,\"yes\",\"no\")")
    widths(ws, {"A": 52, "B": 16} | {get_column_letter(c): 11 for c in range(3, 14)})
    ws.freeze_panes = "C23"

    # Pre-load the Solver model (sheet-scoped hidden names read by the Excel Solver add-in)
    sid = wb.sheetnames.index(ws.title)
    q = f"'{ws.title}'!"
    names = {
        "solver_adj": f"{q}$C${first}:$G${lastr}", "solver_opt": f"{q}$B$11", "solver_typ": "1",
        "solver_val": "0", "solver_num": "3", "solver_eng": "2", "solver_neg": "1", "solver_ver": "3",
        "solver_lhs1": f"{q}$H${first}:$H${lastr}", "solver_rel1": "2", "solver_rhs1": "1",
        "solver_lhs2": f"{q}$B$9", "solver_rel2": "1", "solver_rhs2": f"{q}$B$8",
        "solver_lhs3": f"{q}$C${first}:$G${lastr}", "solver_rel3": "5", "solver_rhs3": '"binary"',
    }
    for k, v in names.items():
        ws.defined_names[k] = DefinedName(k, attr_text=v, localSheetId=sid, hidden=True)


def sheet_frontier(wb, frontier: pd.DataFrame, cur):
    ws = wb.create_sheet("Frontier")
    put(ws, "A1", "Efficient frontier — fill rate vs. average inventory (evaluation year, full pipeline)", F_TITLE)
    put(ws, "A2", "Values from data/processed/budget_frontier.parquet (scripts/07_budget_optimization.py). "
                  "Allocations chosen on the calibration year, scored on the evaluation year.", F_NOTE)
    header_row(ws, 4, ["Item-level optimum: inventory ($)", "Item-level optimum: fill rate",
                       "Uniform service level: inventory ($)", "Uniform service level: fill rate",
                       "Today's rule: inventory ($)", "Today's rule: fill rate"])
    ws.row_dimensions[4].height = 30
    it = frontier[frontier.method == "item-level optimum"].sort_values("eval_inv")
    un = frontier[frontier.method == "uniform CSL"].sort_values("eval_inv")
    for i, r in enumerate(it.itertuples(), start=5):
        put(ws, f"A{i}", float(r.eval_inv), F_IN, USD)
        put(ws, f"B{i}", float(r.eval_fill), F_IN, PCT2)
    for i, r in enumerate(un.itertuples(), start=5):
        put(ws, f"C{i}", float(r.eval_inv), F_IN, USD)
        put(ws, f"D{i}", float(r.eval_fill), F_IN, PCT2)
    put(ws, "E5", float(cur[1]), F_IN, USD)
    put(ws, "F5", float(cur[0]), F_IN, PCT2)
    widths(ws, {c: 22 for c in "ABCDEF"})

    ch = ScatterChart()
    ch.title = "Fill rate vs. average inventory"
    ch.style = 13
    ch.x_axis.title = "Average inventory at cost ($)"
    ch.y_axis.title = "Fill rate"
    ch.y_axis.number_format = "0%"
    ch.x_axis.number_format = "$#,##0"
    for xcol, ycol, n_rows, name, color in [("A", "B", len(it), "Item-level optimum", "257DE0"),
                                            ("C", "D", len(un), "Uniform service level", "666666"),
                                            ("E", "F", 1, "Today's rule", "F47230")]:
        xs = Reference(ws, range_string=f"Frontier!${xcol}$5:${xcol}${4 + n_rows}")
        ys = Reference(ws, range_string=f"Frontier!${ycol}$5:${ycol}${4 + n_rows}")
        se = Series(ys, xs, title=name)
        se.marker.symbol = "circle"
        se.marker.size = 7
        se.marker.graphicalProperties.solidFill = color
        se.marker.graphicalProperties.line.solidFill = color
        if name == "Today's rule":
            se.graphicalProperties.line.noFill = True
            se.marker.size = 10
        else:
            se.graphicalProperties.line.solidFill = color
            se.graphicalProperties.line.width = 22000
        ch.series.append(se)
    ch.roundedCorners = False
    ch.legend.position = "b"
    ch.legend.overlay = False
    ch.title.overlay = False
    ch.x_axis.title.overlay = False
    ch.y_axis.title.overlay = False
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.y_axis.scaling.min = 0.93
    ch.y_axis.scaling.max = 1.0
    ch.height, ch.width = 10, 18
    ws.add_chart(ch, "H4")


# ----------------------------------------------------------------------------- main
def main() -> None:
    con = connect(read_only=True)
    seg, params, sim, frontier, cur = load(con)
    con.close()
    sample = pick_sample(seg, params, sim)
    budget = float(sample["cur_inv"].sum())
    choice, obj = pulp_reference(sample, budget)
    ex = sample[sample["segment"] == "AX"].iloc[0]

    wb = Workbook()
    sheet_readme(wb, len(sample))
    sheet_inputs(wb)
    sheet_calculator(wb, ex)
    last = sheet_sku(wb, sample)
    sheet_scenarios(wb, last)
    sheet_solver(wb, sample, last, choice, obj, budget)
    sheet_frontier(wb, frontier, cur)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        for row in ws.iter_rows():
            for c in row:
                if c.font is None or c.font.name != FONT:
                    c.font = Font(name=FONT, bold=c.font.bold if c.font else False)
    wb.calculation.fullCalcOnLoad = True
    C.EXCEL_DIR.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"Wrote {OUT}  ({len(sample)} SKUs, PuLP objective {obj:,.1f} units at budget ${budget:,.0f})")


if __name__ == "__main__":
    main()

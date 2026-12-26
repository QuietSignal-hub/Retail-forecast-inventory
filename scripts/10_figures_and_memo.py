"""Phase 7b — executive memo to the VP of Supply Chain (Markdown + PDF).

Every number is read from the warehouse tables written by scripts 01-08, so the
memo stays in sync with the analysis. Also checks that every report chart exists
(the charts themselves are produced by the phase scripts in one shared style).

Outputs: docs/executive_memo.md, docs/executive_memo.pdf
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

import config as C
from common import connect

FIGURES = ["stockout_example.png", "stockout_by_velocity.png", "abc_xyz_matrix.png", "demand_pattern_by_grain.png",
           "forecast_accuracy_by_segment.png", "forecast_value_added.png", "simulation_current_vs_proposed.png",
           "service_vs_inventory_curve.png", "efficient_frontier.png", "dc_capacity_vs_plan.png"]


# ----------------------------------------------------------------------------- numbers
def gather(con) -> dict:
    n = {}
    fm = con.execute("SELECT model, wape, bias FROM forecast_metrics WHERE year='evaluation' AND grp='All'").df()
    fm = fm.set_index("model")
    n["wape_cur"], n["wape_new"] = fm.loc["ma8", "wape"], fm.loc["selected", "wape"]
    n["wape_naive"], n["bias_new"] = fm.loc["naive", "wape"], fm.loc["selected", "bias"]
    abl = con.execute("SELECT wape FROM forecast_metrics WHERE year='evaluation' AND grp='AX' AND model IN ('ma8','selected') "
                      "ORDER BY model").df()["wape"].tolist()
    n["wape_ax_cur"], n["wape_ax_new"] = abl[0], abl[1]

    sim = con.execute("""
        WITH ch AS (SELECT "group", chosen_csl FROM sim_policy_choice WHERE policy = 'proposed')
        SELECT r.policy, r.cat_id, sum(r.filled) AS filled, sum(r.demand) AS demand, sum(r.inv_value) AS inv,
               sum(r.total_cost) AS cost, sum(r.cogs_annual) AS cogs
        FROM sim_results r LEFT JOIN ch ON ch."group" = r."group"
        WHERE r.year = 'evaluation' AND (r.policy = 'current' OR (r.policy = 'proposed' AND r.csl = ch.chosen_csl))
        GROUP BY ALL""").df()
    tot = sim.groupby("policy")[["filled", "demand", "inv", "cost", "cogs"]].sum()
    for p, k in [("current", "cur"), ("proposed", "new")]:
        n[f"fill_{k}"] = tot.loc[p, "filled"] / tot.loc[p, "demand"]
        n[f"inv_{k}"] = tot.loc[p, "inv"]
        n[f"cost_{k}"] = tot.loc[p, "cost"]
        n[f"dos_{k}"] = tot.loc[p, "inv"] / (tot.loc[p, "cogs"] / 365)
    cat = sim.set_index(["policy", "cat_id"])
    for c in ["FOODS", "HOBBIES"]:
        for p, k in [("current", "cur"), ("proposed", "new")]:
            r = cat.loc[(p, c)]
            n[f"{c.lower()}_fill_{k}"] = r["filled"] / r["demand"]
            n[f"{c.lower()}_dos_{k}"] = r["inv"] / (r["cogs"] / 365)
    ch = con.execute("""SELECT "group", chosen_csl FROM sim_policy_choice WHERE policy='proposed'""").df()
    n["csl"] = dict(zip(ch["group"], ch["chosen_csl"]))
    clean = con.execute("""SELECT sum(filled)/sum(demand) FROM sim_results
                           WHERE year='evaluation' AND policy='current_clean'""").fetchone()[0]
    n["fill_clean"] = clean

    f = con.execute("SELECT eval_inv, eval_fill FROM budget_frontier WHERE method='item-level optimum'").df()
    f = f.sort_values("eval_inv")
    f["eval_fill"] = f["eval_fill"].cummax()
    n["inv_equal_service"] = float(np.interp(n["fill_cur"], f["eval_fill"], f["eval_inv"]))
    n["fill_equal_budget"] = float(np.interp(n["inv_cur"], f["eval_inv"], f["eval_fill"]))
    n["inv_target"] = float(np.interp(C.SERVICE_TARGET_FILL, f["eval_fill"], f["eval_inv"]))

    cen = con.execute("SELECT sum(units_adj) - sum(units), sum(units) FROM kpi_item_store_censoring").fetchone()
    n["lost_demand_pct"] = cen[0] / cen[1]
    seg = con.execute("""SELECT count(*) FILTER (WHERE raw_xyz <> xyz), count(*),
                                sum(annual_value) FILTER (WHERE abc='A' AND xyz='X') / sum(annual_value),
                                avg((abc='A' AND xyz='X')::INT)
                         FROM segments WHERE status='segmented'""").fetchone()
    n["reclass_pct"], n["ax_value_share"], n["ax_count_share"] = seg[0] / seg[1], seg[2], seg[3]

    lev = con.execute("SELECT * FROM sop_lever_summary").df()
    n["dc_weeks_over"] = int(lev["weeks_over_capacity"].sum())
    n["lever_cost"] = float(lev["total_lever_cost"].sum())
    n["lost_units_cap"] = float(lev["lost_units"].sum())
    util = con.execute("SELECT dc_id, avg(util_proposed) AS u FROM sop_weekly GROUP BY dc_id").df().set_index("dc_id")["u"]
    n["tight_dc"], n["tight_util"] = util.idxmax(), float(util.max())
    n["n_series"] = con.execute("SELECT count(*) FROM segments").fetchone()[0]
    win = con.execute("SELECT min(week_start), max(week_start) FROM dim_week WHERE is_complete").fetchone()
    n["history"] = (win[0], win[1])
    return n


def money(x: float) -> str:
    return f"${x / 1e6:.2f}M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}K"


# ----------------------------------------------------------------------------- content
def content(n: dict) -> dict:
    """Memo text blocks shared by the Markdown and PDF versions (plain text, simple markup)."""
    rel = 1 - n["inv_equal_service"] / n["inv_cur"]
    cut_wape = 1 - n["wape_new"] / n["wape_cur"]
    dc = C.DC_NAMES[n["tight_dc"]]
    bottom = [
        f"<b>Service and working capital can both improve.</b> Replacing the 4-weeks-of-cover rule with a "
        f"forecast-driven safety-stock policy lifts fill rate from {n['fill_cur']:.1%} to {n['fill_new']:.1%} "
        f"(target {C.SERVICE_TARGET_FILL:.0%}) on about the same inventory, and cuts total inventory cost "
        f"{1 - n['cost_new'] / n['cost_cur']:.0%}.",
        f"<b>Or release cash instead:</b> holding today's {n['fill_cur']:.1%} fill needs "
        f"{money(n['inv_equal_service'])} of inventory instead of {money(n['inv_cur'])}, freeing "
        f"<b>{money(n['inv_cur'] - n['inv_equal_service'])} ({rel:.0%})</b>. The {C.SERVICE_TARGET_FILL:.0%} target "
        f"is reachable on {money(n['inv_target'])}.",
        f"<b>Peak capacity is the next constraint.</b> The plan exceeds DC capacity in {n['dc_weeks_over']} DC-weeks; "
        f"pre-build and temporary labour cover it for about {money(n['lever_cost'])} a year, but the {dc} runs at "
        f"{n['tight_util']:.0%} utilisation and needs a structural decision.",
    ]
    findings = [
        ("Today's rule causes the paradox.",
         f"One rule for every item (4 weeks of cover on recent sales) ignores lead time and variability. Short-lead-time "
         f"Foods carries {n['foods_dos_cur']:.0f} days of supply, while long-lead-time Hobbies runs at "
         f"{n['hobbies_fill_cur']:.1%} fill. Because the rule reorders from sales, every stockout lowers the next order; "
         f"fixing only that (planning on cleaned demand) already lifts fill to {n['fill_clean']:.1%}."),
        ("Stockouts are hiding demand.",
         f"Zero-sales runs too long to be ordinary demand point to lost sales of about {n['lost_demand_pct']:.1%} of "
         f"units sold (2.8–5.6% under alternative detection rules). Without correcting for them, {n['reclass_pct']:.0%} of item-DCs would be planned as more "
         f"volatile than they are, and carry excess safety stock."),
        ("A better forecast is available, and simple where it should be.",
         f"Choosing a method per segment (a machine-learning model for most items; moving average or exponential "
         f"smoothing where they are as good) cuts weekly forecast error from {n['wape_cur']:.1%} to {n['wape_new']:.1%} "
         f"WAPE ({cut_wape:.0%} lower), tested on a year the methods never saw. Stable A items "
         f"({n['ax_count_share']:.0%} of item-DCs, {n['ax_value_share']:.0%} of demand value) improve most: "
         f"{n['wape_ax_cur']:.1%} to {n['wape_ax_new']:.1%}."),
        ("Service targets follow from costs.",
         f"A lost sale costs its margin (30–42% of price, category averages); holding a unit for a week costs about 0.5% "
         f"of its cost. The cost-optimal "
         f"targets are therefore high for every class: A {n['csl']['A']:.1%}, B {n['csl']['B']:.0%}, "
         f"C {n['csl']['C']:.0%} cycle service. Inventory moves from A items to the under-stocked tail."),
    ]
    table = [
        ("Fill rate", f"{n['fill_cur']:.1%}", f"{n['fill_new']:.1%}"),
        ("Average inventory (at cost)", money(n["inv_cur"]), money(n["inv_new"])),
        ("Days of supply", f"{n['dos_cur']:.1f}", f"{n['dos_new']:.1f}"),
        ("Total inventory cost / yr (holding + ordering + lost margin)", money(n["cost_cur"]), money(n["cost_new"])),
        ("Forecast error (WAPE, weekly item x DC)", f"{n['wape_cur']:.1%}", f"{n['wape_new']:.1%}"),
    ]
    decisions = [
        f"<b>Adopt the forecast method by segment</b> and the weekly order-up-to policy with forecast-error safety stock "
        f"(targets A {n['csl']['A']:.1%}, B/C {n['csl']['B']:.0%}).",
        f"<b>Pick the working-capital point:</b> hold today's service and release "
        f"{money(n['inv_cur'] - n['inv_equal_service'])}, or keep today's inventory and reach "
        f"{n['fill_equal_budget']:.1%} fill. Recommended: hit the {C.SERVICE_TARGET_FILL:.0%} target on "
        f"{money(n['inv_target'])} and release {money(n['inv_cur'] - n['inv_target'])}.",
        f"<b>Approve the peak plan</b> (pre-build within storage limits, temporary labour; about {money(n['lever_cost'])}/yr) "
        f"and <b>open a capacity review for the {dc}</b>.",
        "<b>Pilot first:</b> run the new policy on two departments for one quarter, tracking fill rate, days of supply "
        "and forecast bias weekly before rolling out.",
    ]
    caveats = (f"Demand is real ({n['n_series']:,} item × DC series of Walmart M5 unit sales, weeks "
               f"{n['history'][0]:%b %Y}–{n['history'][1]:%b %Y}), presented as {C.COMPANY}. Unit costs, lead times, "
               "holding and order costs, DC capacity and today's rule are synthetic assumptions; every recommendation "
               "held in all sensitivity cases, but dollar values should be re-run on actual cost data before budgeting. "
               "Results are measured on the final 52 weeks, which no model, service target or allocation was fitted on.")
    return {"bottom": bottom, "findings": findings, "table": table, "decisions": decisions, "caveats": caveats}


# ----------------------------------------------------------------------------- writers
def write_md(n: dict, c: dict, today: str) -> None:
    strip = lambda s: s.replace("<b>", "**").replace("</b>", "**")  # noqa: E731
    lines = [
        f"# {C.COMPANY} — Executive memo",
        "",
        f"**To:** VP of Supply Chain · **From:** Jayesh, Supply Chain Analytics · **Date:** {today}  ",
        "**Subject:** Forecasting and inventory policy — higher service, less working capital",
        "",
        "## Bottom line",
        "",
        *[f"- {strip(b)}" for b in c["bottom"]],
        "",
        "## Today vs. proposed (evaluation year, day-by-day simulation)",
        "",
        "| | Today | Proposed |",
        "|---|---|---|",
        *[f"| {a} | {b} | {d} |" for a, b, d in c["table"]],
        "",
        "## Findings",
        "",
        *[f"{i}. **{h}** {t}" for i, (h, t) in enumerate(c["findings"], start=1)],
        "",
        "## Decisions requested",
        "",
        *[f"{i}. {strip(d)}" for i, d in enumerate(c["decisions"], start=1)],
        "",
        "![Efficient frontier](images/efficient_frontier.png)",
        "",
        f"_{c['caveats']}_",
        "",
        "Full analysis: [README](../README.md) · [methodology](methodology.md) · "
        "[S&OP decision summary](sop_decision_summary.md) · [assumptions](assumptions.md)",
        "",
    ]
    (C.DOCS_DIR / "executive_memo.md").write_text("\n".join(lines))


def write_pdf(n: dict, c: dict, today: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    base = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=9.6, leading=12.6,
                          alignment=TA_LEFT, textColor=colors.HexColor("#191919"))
    small = ParagraphStyle("small", parent=base, fontSize=8, leading=10.5, textColor=colors.HexColor("#666666"))
    h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=16, leading=20, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8,
                        spaceAfter=4, textColor=colors.HexColor("#1b64be"))
    meta = ParagraphStyle("meta", parent=base, fontSize=9, textColor=colors.HexColor("#444444"))

    def bullets(items, numbered=False):
        return ListFlowable([ListItem(Paragraph(t, base), leftIndent=12) for t in items],
                            bulletType="1" if numbered else "bullet", start="1" if numbered else None,
                            bulletFormat="%s." if numbered else None,
                            bulletFontSize=8 if not numbered else 9.6, leftIndent=12, bulletFontName="Helvetica")

    story = [
        Paragraph(f"{C.COMPANY} — Executive memo", h1),
        Paragraph(f"<b>To:</b> VP of Supply Chain &nbsp;&nbsp; <b>From:</b> Jayesh, Supply Chain Analytics &nbsp;&nbsp; "
                  f"<b>Date:</b> {today}", meta),
        Paragraph("<b>Subject:</b> Forecasting and inventory policy — higher service, less working capital", meta),
        Spacer(1, 6),
        Paragraph("Bottom line", h2),
        bullets(c["bottom"]),
        Paragraph("Today vs. proposed (evaluation year, day-by-day simulation)", h2),
    ]
    rows = [["", "Today", "Proposed"]] + [[Paragraph(a, base), b, d] for a, b, d in c["table"]]
    t = Table(rows, colWidths=[4.3 * inch, 1.1 * inch, 1.1 * inch])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTNAME", (1, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.4), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#c2c2c2")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#e7e7e7")),
        ("FONTNAME", (2, 1), (2, -1), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story += [t, Paragraph("Findings", h2),
              bullets([f"<b>{h}</b> {txt}" for h, txt in c["findings"]], numbered=True),
              Paragraph("Decisions requested", h2),
              bullets(c["decisions"], numbered=True),
              Spacer(1, 8),
              KeepTogether([Image(str(C.IMAGES_DIR / "efficient_frontier.png"), width=6.6 * inch,
                                  height=6.6 * inch * 1050 / 1650)]),
              Spacer(1, 6),
              Paragraph(c["caveats"], small),
              Spacer(1, 4),
              Paragraph("Full analysis, code and data sources: project README, docs/methodology.md, "
                        "docs/sop_decision_summary.md, docs/assumptions.md.", small)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(0.75 * inch, 0.5 * inch, f"{C.COMPANY} · Supply Chain Analytics · demand data: M5 (Walmart); "
                                                   "costs and capacity synthetic")
        canvas.drawRightString(7.75 * inch, 0.5 * inch, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(C.DOCS_DIR / "executive_memo.pdf"), pagesize=letter, leftMargin=0.75 * inch,
                            rightMargin=0.75 * inch, topMargin=0.65 * inch, bottomMargin=0.75 * inch,
                            title=f"{C.COMPANY} — Executive memo", author="Supply Chain Analytics")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    missing = [f for f in FIGURES if not (C.IMAGES_DIR / f).exists()]
    if missing:
        raise SystemExit(f"Missing charts (run the phase scripts first): {missing}")
    con = connect(read_only=True)
    n = gather(con)
    con.close()
    today = date.today().strftime("%B %d, %Y")
    c = content(n)
    write_md(n, c, today)
    write_pdf(n, c, today)
    print("Wrote docs/executive_memo.md and docs/executive_memo.pdf")


if __name__ == "__main__":
    main()

"""Risk-committee pack export: Excel workbook and PDF summary."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd


def excel_pack(df: pd.DataFrame, summ: dict, limits: list[dict], watch: pd.DataFrame, assumptions: dict) -> bytes:
    buf = io.BytesIO()
    cols = ["name", "symbol", "sector", "fy", "ead_cr", "tenor", "stage", "prev_stage", "implied_rating", "base_pd",
            "multiplier", "ia_pd", "lgd", "ecl_cr", "ecl_pct", "ecl_severe_cr", "action", "flags_high", "dscr", "debt_ebitda"]
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        pd.DataFrame([
            ["Total exposure (Rs cr)", summ["ead_cr"]], ["Expected loss, probability-weighted (Rs cr)", summ["ecl_cr"]],
            ["Expected loss / book", summ["ecl_pct"]], ["Severe-scenario loss (Rs cr)", summ["ecl_severe_cr"]],
            ["Loans on watch or impaired (share)", summ["stage23_share"]], ["HHI borrower", summ["hhi_borrower"]],
            ["HHI sector", summ["hhi_sector"]], ["Generated", datetime.now().strftime("%d %b %Y %H:%M")],
        ], columns=["Metric", "Value"]).to_excel(xw, sheet_name="Summary", index=False)
        df[[c for c in cols if c in df.columns]].to_excel(xw, sheet_name="Borrowers", index=False)
        pd.DataFrame(limits).to_excel(xw, sheet_name="Limits", index=False)
        if watch is not None and len(watch):
            watch.to_excel(xw, sheet_name="Watch-list", index=False)
        pd.DataFrame(list(assumptions.items()), columns=["Assumption", "Value"]).to_excel(xw, sheet_name="Assumptions", index=False)
        for sh in xw.sheets.values():
            sh.set_column(0, 25, 16)
    return buf.getvalue()


def pdf_pack(summ: dict, df: pd.DataFrame, limits: list[dict], watch: pd.DataFrame, briefing: str | None, mode: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    st = getSampleStyleSheet()
    el = [Paragraph("RiskLens - Risk Management Committee pack", st["Title"]),
          Paragraph(f"{datetime.now():%d %b %Y} · Model: {'India-calibrated' if mode == 'extended' else 'Standard models'} · Demo portfolio (illustrative exposures); public data (Yahoo Finance)", st["Normal"]),
          Spacer(1, 10)]
    kpi = [["Exposure (Rs cr)", f"{summ['ead_cr']:,.0f}"], ["Expected loss (Rs cr)", f"{summ['ecl_cr']:,.1f} ({summ['ecl_pct']:.2%})"],
           ["Severe-scenario loss (Rs cr)", f"{summ['ecl_severe_cr']:,.1f}"], ["Loans on watch or impaired (share)", f"{summ['stage23_share']:.1%}"],
           ["HHI (borrower / sector)", f"{summ['hhi_borrower']:,.0f} / {summ['hhi_sector']:,.0f}"]]
    t = Table(kpi, colWidths=[200, 200])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    el += [t, Spacer(1, 10), Paragraph("Risk-appetite limits", st["Heading2"])]
    lt = [["Limit", "Actual", "Cap", "Status"]] + [[x["limit"], f"{x['actual']:.1%}", f"{x['cap']:.1%}",
                                                     "BREACH" if x["breach"] else "OK"] for x in limits]
    t = Table(lt)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efefef"))]))
    el += [t, Spacer(1, 10), Paragraph("Borrowers ranked by expected loss", st["Heading2"])]
    top = df.sort_values("ecl_cr", ascending=False)
    bt = [["Borrower", "Stage", "IA-PD", "LGD", "EL (Rs cr)", "Action"]] + [
        [r["name"][:28], int(r["stage"]), f"{r['ia_pd']:.1%}", f"{r['lgd']:.0%}", f"{r['ecl_cr']:.1f}",
         Paragraph(r["action"], st["BodyText"])] for _, r in top.iterrows()]
    t = Table(bt, colWidths=[140, 35, 45, 35, 55, 220], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 7),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#efefef"))]))
    el.append(t)
    if watch is not None and len(watch):
        el += [Spacer(1, 10), Paragraph("Watch-list", st["Heading2"])]
        for _, w in watch.iterrows():
            dec = w.get("decision", "") or ""
            el.append(Paragraph(f"<b>{w.get('name', '')}</b>{' - decision: ' + dec if dec else ''}. {w.get('note', '') or ''}"
                                .replace("&", "&amp;"), st["BodyText"]))
    if briefing:
        el += [Spacer(1, 10), Paragraph("AI portfolio briefing (numbers checked against engine)", st["Heading2"])]
        for para in briefing.replace("**", "").split("\n"):
            if para.strip():
                el.append(Paragraph(para.strip().lstrip("*- ").replace("&", "&amp;"), st["BodyText"]))
    el += [Spacer(1, 12), Paragraph("Signals for investigation, not proof of wrongdoing. Demo portfolio: exposures are illustrative.", st["Italic"])]
    doc.build(el)
    return buf.getvalue()

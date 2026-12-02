"""Class-framework views for the borrower page: each one reproduces a table or framework
from the FSAFA slides, filled with the borrower's live numbers."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from ratios import light

DOT = {"green": "🟢", "amber": "🟡", "red": "🔴", "grey": "⚪"}
WORD = {"green": "Healthy", "amber": "Borderline", "red": "Weak", "grey": "No rule"}
COL = {"green": "#0aac23", "amber": "#fbb315", "red": "#dc3c3d", "grey": "#b8b8b8"}


def ok(v):
    return v is not None and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))


def f(v, k="x"):
    if not ok(v):
        return "–"
    return {"pct": f"{v * 100:.1f}%", "x": f"{v:.2f}x", "days": f"{v:.0f} days", "cr": f"₹{v / 1e7:,.0f} cr",
            "pd": f"{v * 100:.2f}%"}.get(k, f"{v:.2f}")


def _lt(v, good, bad):
    """traffic light for an ad-hoc threshold pair (direction inferred)."""
    if not ok(v):
        return "grey"
    if good > bad:
        return "green" if v >= good else ("red" if v <= bad else "amber")
    return "green" if v <= good else ("red" if v >= bad else "amber")


# ------------------------------------------------------------------ Session 1-2 role table
def role_lens(a: dict, comp) -> None:
    """The 'Financial numbers that matter' table from Session 1-2, with this borrower's values."""
    r, y = a["ratios"], a["year"]
    fin = comp.fin
    row = fin.loc[y]
    prev = fin.loc[y - 1] if (y - 1) in fin.index else None
    pat_g = (row.pat / prev.pat - 1) if prev is not None and ok(prev.pat) and prev.pat > 0 else float("nan")
    b = a["scenarios"]["Base"]
    roles = [
        ("Banker", "Will I get my money back?", [("Cash from operations", f(row.cfo, "cr")), ("DSCR", f(r["dscr"]))],
         light("dscr", r["dscr"])),
        ("Credit Analyst", "Will the borrower default?", [("Debt / Equity", f(r["debt_equity"])), ("Interest cover", f(r["icr"]))],
         light("icr", r["icr"])),
        ("Wealth Manager", "Will client wealth grow?", [("ROE", f(r["roe"], "pct")), ("EPS growth", f(r["eps_growth"], "pct"))],
         light("roe", r["roe"])),
        ("Investor", "Will share price rise?", [("Profit growth", f(pat_g, "pct")), ("Cash / profit", f(r["cfo_pat"]))],
         light("cfo_pat", r["cfo_pat"])),
        ("Strategy Manager", "Will this business create value?", [("ROCE", f(r["roce"], "pct")), ("EBITDA margin", f(r["ebitda_margin"], "pct"))],
         light("roce", r["roce"])),
        ("Project Finance", "Will it generate enough cash?", [("DSCR", f(r["dscr"])), ("LLCR (5-yr)", f(r["llcr"]))],
         light("llcr", r["llcr"])),
        ("Risk Manager", "How much can we lose?", [("Default rate", f(b["ia_pd"], "pd")), ("Loss rate", f(b["lgd"], "pct"))],
         {1: "green", 2: "amber", 3: "red"}[a["stage"]]),
        ("Market Analyst", "What moves the market?", [("P/E", f(r["pe"])), ("EPS growth", f(r["eps_growth"], "pct"))],
         "grey"),
    ]
    st.markdown("#### What each finance role would look at")
    st.caption("The 'numbers that matter' table from Session 1-2, filled in for this borrower. RiskLens is built for the "
               "**Risk Manager**; the other cards show the same company through each role's lens.")
    for i in range(0, 8, 4):
        cols = st.columns(4)
        for col, (role, q, nums, lt) in zip(cols, roles[i:i + 4]):
            me = role == "Risk Manager"
            body = "".join(f"<div style='display:flex;justify-content:space-between;font-size:0.9em'><span>{k}</span><b>{v}</b></div>"
                           for k, v in nums)
            col.markdown(
                f"<div style='border:{'2px solid #257de0' if me else '1px solid #e2e8f0'};border-top:4px solid {COL[lt]};"
                f"border-radius:8px;padding:8px 10px;margin-bottom:10px;background:{'#eff6ff' if me else '#fff'};min-height:118px'>"
                f"<div style='font-weight:600;display:flex;justify-content:space-between'><span>{DOT[lt]} {role}{' · this app' if me else ''}</span>"
                f"<span style='font-size:0.75em;font-weight:500;color:#475569'>{WORD[lt]}</span></div>"
                f"<div style='font-size:0.78em;color:#64748b;margin-bottom:4px'>{q}</div>{body}</div>",
                unsafe_allow_html=True)
    st.caption("Market Analyst's real number is the earnings surprise, which needs analyst forecasts that free data doesn't have, "
               "so P/E and EPS growth stand in.")


# ------------------------------------------------------------------ Session 5-6 seven steps
STEPS = [
    ("Current ratio", "Does liquidity appear adequate?", "current_ratio", "x"),
    ("Working-capital days", "How many days of sales are blocked?", "wc_days", "days"),
    ("Operating cash flow ratio", "Is the business generating cash?", "ocf_ratio", "x"),
    ("Cash conversion efficiency (CFO / EBITDA)", "Should we trust EBITDA margins?", "cce", "pct"),
    ("Accrual ratio (Sloan)", "Are profits supported by cash?", "sloan", "pct"),
    ("Time-adjusted current ratio (TACR)", "What if assets turn to cash slowly?", "weighted_cr", "x"),
    ("Defensive interval ratio", "How long can it survive if revenue stops?", "dir_days", "days"),
]


def liquidity_diagnostic(a: dict) -> None:
    r = a["ratios"]
    st.markdown("#### Liquidity diagnostic: the 7 steps from Session 5-6")
    rows, lts = [], []
    for i, (name, q, key, k) in enumerate(STEPS, 1):
        lt = light(key, r.get(key))
        lts.append(lt)
        rows.append({"Step": i, "Ratio": name, "Question it answers": q, "Value": f(r.get(key), k), "Signal": f"{DOT[lt]} {WORD[lt]}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    paper = lts[0] in ("green", "amber")
    cash_red = sum(1 for x in (lts[2], lts[3], lts[4]) if x == "red")
    if paper and cash_red >= 2:
        msg = ("**Looks liquid on paper, but cash says otherwise.** The current ratio is acceptable, yet the cash-based steps "
               "are weak. As the slides put it, liquidity is not about reported profit.")
        st.warning(msg)
    elif cash_red >= 2:
        st.error("**Liquidity is weak on both paper and cash measures.** Expect the borrower to ask for more working-capital credit.")
    elif lts[0] == "red" and cash_red == 0:
        st.info("**The current ratio looks weak, but cash generation is fine.** Common in businesses that collect fast "
                "(the slides' 'industries where current ratio is misleading').")
    else:
        st.success("**Liquidity holds up on both paper and cash measures.**")


# ------------------------------------------------------------------ Session 1-2 DuPont
def dupont(a: dict) -> None:
    rt = a["ratio_table"]
    years = list(rt.columns)[-3:]
    st.markdown("#### DuPont: where does the return on equity come from? (Session 1-2)")
    c1, c2 = st.columns(2)

    def tree(keys, labels, title, ks):
        rows = []
        for y in years:
            rows.append({"FY": f"FY{y}", **{lab: f(rt.loc[key, y] if key in rt.index else float("nan"), k)
                                            for key, lab, k in zip(keys, labels, ks)}})
        st.markdown(f"**{title}**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with c1:
        tree(["npm", "ato", "em", "roe"], ["Net margin", "× Asset turnover", "× Equity multiplier", "= ROE"],
             "3-step: ROE = NPM × ATO × EM", ["pct", "x", "x", "pct"])
    with c2:
        tree(["ebit_margin", "interest_burden", "tax_burden", "npm"], ["EBIT margin", "× Interest burden", "× Tax burden", "= Net margin"],
             "Modified: NPM = EBIT margin × IB × TB", ["pct", "x", "x", "pct"])
    em = rt.loc["em", years[-1]] if "em" in rt.index else float("nan")
    ib = rt.loc["interest_burden", years[-1]] if "interest_burden" in rt.index else float("nan")
    if ok(em) and em > 3:
        st.caption(f"⚠ ROE leans on borrowing (equity multiplier {em:.1f}x): returns are being bought with debt, which is the lender's risk.")
    if ok(ib) and ib < 0.6:
        st.caption(f"⚠ Interest eats {(1 - ib) * 100:.0f}% of operating profit (interest burden {ib:.2f}).")


# ------------------------------------------------------------------ Session 7-8 Coffee Day ratios + CPS + Fraud triangle
FACTS = [("rp_adv", "Advances / loans to related parties (₹ cr)"),
         ("purchases", "Purchases booked this year (₹ cr)"),
         ("sec_now", "Secured borrowings, this year (₹ cr)"),
         ("sec_prev", "Secured borrowings, last year (₹ cr)"),
         ("unsec_now", "Unsecured borrowings, this year (₹ cr)"),
         ("unsec_prev", "Unsecured borrowings, last year (₹ cr)")]


AR_MAP = {"advances_and_loans_to_related_parties_cr": "rp_adv", "purchases_of_materials_and_stock_in_trade_cr": "purchases",
          "secured_borrowings_current_year_cr": "sec_now", "secured_borrowings_previous_year_cr": "sec_prev",
          "unsecured_borrowings_current_year_cr": "unsec_now", "unsecured_borrowings_previous_year_cr": "unsec_prev"}


def queue_ai_facts(sym: str, res: dict) -> int:
    """Store numbers the AI read from the annual report; applied before the inputs are drawn on the next run."""
    pend = {}
    for src, k in AR_MAP.items():
        v = res.get(src)
        try:
            v = float(str(v).replace(",", "")) if v not in (None, "", "null") else None
        except ValueError:
            v = None
        if v is not None and v >= 0:
            pend[k] = v
    st.session_state[f"arf_pending_{sym}"] = pend
    return len(pend)


def facts_inputs(sym: str) -> None:
    ss = st.session_state
    for k, v in ss.pop(f"arf_pending_{sym}", {}).items():
        ss[f"arf_{k}_{sym}"] = v
        ss.pop(f"w_arf_{k}_{sym}", None)
    st.caption("Only the annual report has these. Type them in, or let the AI analyst tab read the PDF and fill them in.")
    c1, c2 = st.columns(2)
    for i, (k, lab) in enumerate(FACTS):
        store, wk = f"arf_{k}_{sym}", f"w_arf_{k}_{sym}"
        (c1 if i % 2 == 0 else c2).number_input(lab, min_value=0.0, value=ss.get(store), step=10.0, key=wk, placeholder="not entered",
                                                on_change=lambda s_=store, w_=wk: ss.__setitem__(s_, ss[w_]))


def facts(sym: str) -> dict:
    return {k: st.session_state.get(f"arf_{k}_{sym}") for k, _ in FACTS}


def forensic_extras(a: dict, comp, sym: str) -> None:
    r, y = a["ratios"], a["year"]
    row = comp.fin.loc[y]
    prev = comp.fin.loc[y - 1] if (y - 1) in comp.fin.index else None
    fx = facts(sym)
    rev_cr = row.revenue / 1e7 if ok(row.revenue) else float("nan")
    st.markdown("#### Coffee Day checks and Collateral Propensity Score (Sessions 7-8, 11-12)")
    n_in = sum(1 for v in fx.values() if ok(v))
    with st.expander(f"Annual-report figures · {n_in} of {len(FACTS)} entered", expanded=n_in == 0):
        facts_inputs(sym)
    fx = facts(sym)
    rows = []
    # Advance-to-revenue
    if ok(fx["rp_adv"]) and ok(rev_cr) and rev_cr > 0:
        v = fx["rp_adv"] / rev_cr
        lt = _lt(v, 0.10, 0.50)
        rows.append(["Advance-to-revenue", "Related-party advances / Revenue", f"{v * 100:.0f}%", f"{DOT[lt]} normal 2-10%, above 50% = huge red flag", "S7-8 (CDEL: 83%)"])
    else:
        rows.append(["Advance-to-revenue", "Related-party advances / Revenue", "–", "⚪ needs the annual report figure", "S7-8 (CDEL: 83%)"])
    # Purchase-to-inventory
    dinv = (row.inv - prev.inv) / 1e7 if prev is not None and ok(row.inv, ) and ok(prev.inv) else float("nan")
    if ok(fx["purchases"]) and ok(dinv) and dinv > 0:
        v = fx["purchases"] / dinv
        lt = _lt(v, 20, 60)
        rows.append(["Purchase-to-inventory", "Purchases / Increase in inventory", f"{v:.0f}x", f"{DOT[lt]} purchases should show up in stock or sales", "S7-8 (120x case)"])
    else:
        why = "inventory did not rise this year" if ok(dinv) and dinv <= 0 else "needs purchases from the annual report"
        rows.append(["Purchase-to-inventory", "Purchases / Increase in inventory", "–", f"⚪ {why}", "S7-8 (120x case)"])
    # CPS
    if all(ok(fx[k]) for k in ("sec_now", "sec_prev", "unsec_now", "unsec_prev")) and (fx["sec_now"] + fx["unsec_now"]) > 0 \
            and (fx["sec_prev"] + fx["unsec_prev"]) > 0:
        s_now = fx["sec_now"] / (fx["sec_now"] + fx["unsec_now"])
        s_prev = fx["sec_prev"] / (fx["sec_prev"] + fx["unsec_prev"])
        cps = s_now - s_prev
        lt = "red" if cps < -0.10 else ("amber" if cps < -0.03 else "green")
        rows.append(["Collateral Propensity Score", "Secured share of debt, change vs last year", f"{cps * 100:+.0f} pts ({s_prev * 100:.0f}% → {s_now * 100:.0f}%)",
                     f"{DOT[lt]} a shift to unsecured debt can mean assets are already pledged", "S11-12 (IL&FS, DHFL)"])
    else:
        rows.append(["Collateral Propensity Score", "Secured share of debt, change vs last year", "–", "⚪ needs secured/unsecured split from the annual report", "S11-12 (IL&FS, DHFL)"])
    st.dataframe(pd.DataFrame(rows, columns=["Check", "Formula", "Value", "Reading", "Session"]), hide_index=True, width="stretch")

    # Fraud triangle
    st.markdown("#### Fraud triangle (Session 7-8, Coffee Day case)")
    integ = a["integrity"]
    gov_issue = st.session_state.get(f"gov_a_{sym}", False)
    pressure = [
        ("High debt pressure", ok(r["debt_ebitda"]) and r["debt_ebitda"] > 4, f"Debt / EBITDA {f(r['debt_ebitda'])}"),
        ("Cash-flow crunch", (ok(r["dscr"]) and r["dscr"] < 1) or (ok(r["fcf_margin"]) and r["fcf_margin"] < 0),
         f"DSCR {f(r['dscr'])}, FCF margin {f(r['fcf_margin'], 'pct')}"),
        ("Growth beyond what it can fund", ok(r["growth_gap"]) and r["growth_gap"] > 0.15, f"growth above SGR {f(r['growth_gap'], 'pct')}"),
        ("Profit falling", ok(r.get("eps_growth")) and r["eps_growth"] < -0.2, f"EPS growth {f(r.get('eps_growth'), 'pct')}"),
    ]
    adv = facts(sym)["rp_adv"]
    opportunity = [
        ("Large related-party advances", ok(adv) and ok(rev_cr) and rev_cr > 0 and adv / rev_cr > 0.10,
         "from annual-report facts" if ok(adv) else "not entered"),
        ("Audit issue / auditor resigned", gov_issue, "ticked" if gov_issue else "not ticked"),
        ("Accruals give room to manage profit", ok(r["sloan"]) and r["sloan"] > 0.10, f"Sloan {f(r['sloan'], 'pct')}"),
    ]
    rational = [
        ("Beneish says manipulation likely", bool(integ["fired"].get("m_score")), "M-score above −2.22"),
        ("Profit not turning into cash for years", bool(integ["fired"].get("cfo_gap")), "negative CFO with positive profit"),
        ("Many Montier red flags", bool(integ["fired"].get("c_score")), "C-score 4 or more"),
    ]
    c1, c2, c3 = st.columns(3)
    for col, title, items, note in [(c1, "Pressure", pressure, "motive to flatter the numbers"),
                                    (c2, "Opportunity", opportunity, "weak controls let it happen"),
                                    (c3, "Rationalisation", rational, "signs it may already be happening")]:
        n = sum(1 for _, on, _ in items if on)
        lt = "red" if n >= 2 else ("amber" if n == 1 else "green")
        body = "".join(f"<div style='font-size:0.88em'>{'🔴' if on else '⚪'} {lab} <span style='color:#64748b'>({why})</span></div>"
                       for lab, on, why in items)
        col.markdown(f"<div style='border:1px solid #e2e8f0;border-top:4px solid {COL[lt]};border-radius:8px;padding:8px 10px;min-height:170px'>"
                     f"<b>{title}</b> · {n} of {len(items)}<div style='font-size:0.78em;color:#64748b;margin-bottom:4px'>{note}</div>{body}</div>",
                     unsafe_allow_html=True)
    st.caption("Rationalisation is a state of mind and can't be measured directly; the third side uses the forensic scores as evidence "
               "that numbers may already be managed. When all three sides light up, the slides' advice applies: investigate before lending more.")

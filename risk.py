"""Risk engine (methodology section 4): base PD -> Integrity-Adjusted PD -> LGD -> Stage ->
scenario-weighted ECL -> action. Plus deterministic red flags for the borrower view."""
from __future__ import annotations

import math

import pandas as pd

import calibration as K
import config as C
import forensic as F
from data import Company
from ratios import div, ok, ratio_table, year_ratios

NAN = float("nan")


def _pd_1y(d: dict) -> tuple[float, dict]:
    """Base 12-month PD = average of Ohlson (2-year horizon, converted to 1 year) and Zmijewski."""
    oh2 = d.get("ohlson_p", NAN)
    oh1 = 1 - math.sqrt(1 - oh2) if ok(oh2) and oh2 < 1 else (1.0 if ok(oh2) else NAN)
    zm = d.get("zmijewski_p", NAN)
    parts = {"Ohlson (1y)": oh1, "Zmijewski": zm}
    vals = [v for v in parts.values() if ok(v)]
    return (sum(vals) / len(vals) if vals else NAN), parts


def base_pd(c: Company, y: int, row, mode: str) -> tuple[float, dict]:
    """Syllabus mode: Ohlson + Zmijewski (Sessions 9-12). Extended mode: calibrated PD
    (Altman EM-score implied rating -> Indian default rates, blended with Merton market PD)."""
    d = F.distress(c, y, fin_row=row)
    if mode == "extended":
        cal = K.calibrated_pd(c, y, row)
        if ok(cal["pd"]):
            return cal["pd"], {"distress": d, "calibration": cal}
    p, parts = _pd_1y(d)
    return p, {"distress": d, "parts": parts}


def integrity(c: Company, y: int, governance: dict | None = None) -> dict:
    """Integrity multiplier: forensic evidence that the statements may overstate health."""
    gov = governance or {}
    b, m = F.beneish(c, y), F.montier(c, y)
    r = year_ratios(c, y)
    bf = F.benford(c, upto=y)
    fired = {
        "m_score": bool(b.get("flag")),
        "sloan": ok(r["sloan"]) and r["sloan"] > 0.10,
        "c_score": ok(m["score"]) and m["score"] >= 4,
        "cfo_gap": F.cfo_gap_years(c, y) >= 2,
        "benford": bool(bf.get("flag")),
        "audit": bool(gov.get("audit_issue")),
    }
    mult = 1 + sum(C.INTEGRITY_UPLIFTS[k][0] for k, v in fired.items() if v and k in C.INTEGRITY_UPLIFTS)
    return {"multiplier": mult, "fired": fired, "beneish": b, "montier": m, "benford": bf}


def lgd(row: pd.Series, collection_haircut: float = 0.0) -> dict:
    w = C.REALISABLE
    recov = (row.cash * w["cash"] + row.recv * w["receivables"] * (1 - collection_haircut)
             + row.inv * w["inventory"] + row.ppe * C.PPE_RECOVERY)
    cover = div(recov, row.debt) if row.debt > 0 else NAN
    raw = 1 - min(1.0, cover) if ok(cover) else C.LGD_FLOOR
    return {"lgd": min(max(raw, C.LGD_FLOOR), C.LGD_CAP), "recovery_value": recov, "asset_cover": cover}


def shock_row(c: Company, y: int, sc: dict) -> pd.Series:
    """Apply a scenario to year y: EBITDA shock, interest-rate shock, collection haircut."""
    a = c.fin.loc[y].copy()
    tr = year_ratios(c, y)["tax_rate"]
    d_ebitda = a.ebitda_norm * sc["ebitda_shock"] if a.ebitda_norm > 0 else 0.0
    d_int = a.debt * sc["rate_shock"]
    for k in ["ebitda_norm", "ebitda", "ebit_core", "ebit", "op_income"]:
        a[k] = a[k] + d_ebitda
    a["interest"] = a.interest + d_int
    d_pbt = d_ebitda - d_int
    a["pbt"] = a.pbt + d_pbt
    after_tax = d_pbt * (1 - tr) if d_pbt > 0 else d_pbt * (1 - tr * 0.5)  # losses get only partial tax relief
    for k in ["pat", "pat_cont", "pat_core"]:
        a[k] = a[k] + after_tax
    a["cfo"] = a.cfo + after_tax
    a["recv"] = a.recv  # collection haircut applied inside LGD
    return a


def stage_of(c: Company, y: int, ia_pd: float, prev_ia_pd: float, votes_n: int, integ: dict, r: dict,
             governance: dict | None) -> tuple[int, list[str]]:
    gov = governance or {}
    why3, why2 = [], []
    # Stage 3 = credit-impaired. Public data cannot see missed payments, so we require hard evidence:
    # negative net worth AND earnings below interest cost, or a reported default.
    if r.get("neg_equity") and ok(r["icr"]) and r["icr"] < 1:
        why3.append("Negative net worth, and operating profit does not cover interest")
    if gov.get("defaulted"):
        why3.append("Default / 'D' rating reported")
    if why3:
        return 3, why3
    if ok(ia_pd) and ia_pd > C.STAGE2_PD_ABS:
        why2.append(f"Default probability {ia_pd:.1%} is above the {C.STAGE2_PD_ABS:.0%} watch line")
    if ok(ia_pd, prev_ia_pd) and ia_pd >= C.STAGE2_PD_MULT * prev_ia_pd and ia_pd - prev_ia_pd >= C.STAGE2_PD_MIN_CHANGE:
        why2.append(f"Default probability more than doubled in a year ({prev_ia_pd:.1%} to {ia_pd:.1%})")
    if votes_n >= C.STAGE2_DISTRESS_VOTES:
        why2.append(f"{votes_n} of 5 bankruptcy models in the danger zone")
    if integ["fired"].get("m_score") and integ["fired"].get("sloan"):
        why2.append("Beneish says manipulation is likely, and profits rely on accruals")
    if integ["fired"]["cfo_gap"]:
        why2.append("Profits without operating cash in 2 of 3 years")
    if gov.get("audit_issue"):
        why2.append("Audit opinion / auditor resignation issue")
    if r.get("neg_equity"):
        why2.append("Negative net worth")
    icr_prev = year_ratios(c, y - 1)["icr"] if (y - 1) in c.fin.index else NAN
    if ok(r["icr"], icr_prev) and r["icr"] < 1 and icr_prev < 1:
        why2.append("Operating profit below interest cost for 2 years")
    return (2, why2) if why2 else (1, ["No significant increase in credit risk detected"])


def action(stage: int, ia_pd: float, forensic_flags: int) -> str:
    if stage == 3:
        return "Exit / restructure; full lifetime provision"
    if stage == 2:
        if forensic_flags or (ok(ia_pd) and ia_pd > 0.20):
            return "Reduce limit, demand additional security, forensic review"
        return "Watch-list: tighten covenants, quarterly review"
    if forensic_flags or (ok(ia_pd) and ia_pd > 0.05):
        return "Watch-list: monitor next results closely"
    return "Maintain"


def assess(c: Company, ead_cr: float = 100.0, tenor: float = 3.0, governance: dict | None = None,
           year: int | None = None, mode: str = "syllabus", scenarios: dict | None = None) -> dict:
    """Full borrower assessment. mode = 'syllabus' (course models only) or 'extended'
    (adds calibrated PD, market-implied PD, ECL staging with lifetime PD).
    `year` restricts data to that fiscal year (back-tests, prior-year comparisons)."""
    if c.financial_firm:
        return {"applicable": False, "reason": "Banks/NBFCs/insurers need a different framework "
                                               "(M-score, Z-score and accrual models do not apply - Session 7-8)."}
    cc = c.upto(year) if year else c
    y = int(cc.fin.index.max())
    r = year_ratios(cc, y)
    integ = integrity(cc, y, governance)
    mult = integ["multiplier"]

    prev_ia = NAN
    if (y - 1) in cc.fin.index and (y - 2) in cc.fin.index:
        cp = cc.upto(y - 1)
        bp, _ = base_pd(cp, y - 1, cp.fin.loc[y - 1], mode)
        prev_ia = min(1.0, bp * integrity(cp, y - 1, governance)["multiplier"]) if ok(bp) else NAN

    scen = {}
    for name, s_ in (scenarios or C.SCENARIOS).items():
        row = shock_row(cc, y, s_) if name != "Base" else cc.fin.loc[y]
        bp, info = base_pd(cc, y, row, mode)
        ia = min(1.0, bp * mult) if ok(bp) else NAN
        lg = lgd(row, s_["collection_haircut"])
        scen[name] = {"weight": s_["weight"], "distress": info["distress"], "base_pd": bp, "pd_info": info,
                      "ia_pd": ia, **lg}

    base = scen["Base"]
    stage, reasons = stage_of(cc, y, base["ia_pd"], prev_ia, base["distress"]["votes_n"], integ, r, governance)
    ead = ead_cr * C.CRORE
    for s_ in scen.values():
        pd1 = s_["ia_pd"]
        if mode == "extended" and stage == 3:
            pdh = 1.0
        elif mode == "extended" and stage == 2:
            pdh = 1 - (1 - pd1) ** max(tenor, 1) if ok(pd1) else NAN
        else:
            pdh = pd1          # syllabus mode: expected loss = 12-month default rate x loss rate x exposure
        s_["pd_horizon"] = pdh
        s_["ecl"] = pdh * s_["lgd"] * ead if ok(pdh) else NAN
    ecl = sum(s_["weight"] * s_["ecl"] for s_ in scen.values() if ok(s_["ecl"]))
    n_forensic = sum(1 for k, v in integ["fired"].items() if v and k in C.INTEGRITY_UPLIFTS)
    flags = red_flags(cc, y, r, integ, base, n_forensic)
    return {
        "applicable": True, "mode": mode, "company": cc, "year": y, "ratios": r, "ratio_table": ratio_table(cc),
        "integrity": integ, "scenarios": scen, "stage": stage, "stage_reasons": reasons,
        "prev_ia_pd": prev_ia, "ead": ead, "tenor": tenor, "ecl": ecl, "ecl_pct": div(ecl, ead),
        "action": action(stage, base["ia_pd"], n_forensic),
        "covenants": covenants(r, integ, stage),
        "rem": F.rem(cc, y), "velocity": F.velocity(cc, y), "lpr": F.lpr(cc, y),
        "piotroski": F.piotroski(cc, y), "cfo_gap_years": F.cfo_gap_years(cc, y), "flags": flags,
    }


def covenants(r: dict, integ: dict, stage: int) -> list[dict]:
    """Covenants tied to the borrower's weak ratios (Session 5-8 debt-sizing logic)."""
    out = []

    def add(name, test, current, why):
        out.append({"covenant": name, "test": test, "current": current, "why": why})

    if ok(r["dscr"]) and r["dscr"] < 1.5:
        add("Minimum DSCR", ">= 1.20x, tested half-yearly", f"{r['dscr']:.2f}x", "Debt service barely covered (S5-6)")
    if ok(r["debt_ebitda"]) and r["debt_ebitda"] > 3:
        add("Maximum Debt / EBITDA", f"<= {max(3.0, round(r['debt_ebitda'] * 0.9, 1))}x, stepping down 0.5x a year",
            f"{r['debt_ebitda']:.1f}x", "Leverage above comfort (S5-8)")
    if ok(r["icr"]) and r["icr"] < 3:
        add("Minimum interest coverage", ">= 2.0x", f"{r['icr']:.2f}x", "Thin interest cover (S5-6)")
    if ok(r["current_ratio"]) and r["current_ratio"] < 1.2:
        add("Minimum current ratio", ">= 1.10x; drawing power against stock & debtors", f"{r['current_ratio']:.2f}x",
            "Liquidity tight (S3-6)")
    if ok(r["dso"]) and r["dso"] > 90:
        add("Receivable ageing cap", "Debtors > 90 days excluded from drawing power", f"{r['dso']:.0f} days",
            "Slow collections (S1-2)")
    if integ["fired"]["m_score"] or integ["fired"]["cfo_gap"] or integ["fired"]["sloan"]:
        add("Forensic information covenant", "Quarterly cash-flow statement + receivable ageing; special audit right",
            "-", "Earnings-quality flags (S7-12)")
    if stage >= 2:
        add("Negative pledge / additional security", "No new secured debt without consent; top-up collateral",
            f"Stage {stage}", "Significant increase in credit risk")
    return out


def red_flags(c, y, r, integ, base, n_forensic) -> list[dict]:
    out = []

    def add(sev, title, detail, case, check):
        out.append({"severity": sev, "title": title, "detail": detail, "case": case, "check": check})

    d = base["distress"]
    if r.get("neg_equity"):
        add("High", "Negative net worth", "Accumulated losses exceed equity capital.", "IL&FS (S1-2, 11-12)",
            "Restructuring plan; promoter support; asset cover")
    if ok(r["dscr"]) and r["dscr"] < 1:
        add("High", "Cannot cover debt service from operations",
            f"DSCR {r['dscr']:.2f}: recurring EBITDA after tax does not cover interest plus current debt.",
            "Debt sizing / DSCR (S5-6)", "Refinancing plan; repayment schedule")
    if d["votes_n"] >= 3:
        add("High", "Distress models agree", f"{d['votes_n']} of 5 models in danger zone: "
            + ", ".join(k for k, v in d["votes"].items() if v) + ".", "IL&FS / Jet Airways", "Liquidity plan; covenant headroom")
    if integ["fired"]["cfo_gap"]:
        add("High", "Profits without cash", "Negative operating cash flow with reported profit in 2 of 3 years.",
            "Byju's / Kore Digital (S3-4, 5-6)", "Receivable ageing; revenue recognition")
    if integ["fired"]["m_score"]:
        b = integ["beneish"]
        drv = sorted(((k, v) for k, v in b["components"].items() if ok(v) and k != "TATA" and v > 1.15), key=lambda t: -t[1])[:3]
        add("High" if integ["fired"]["sloan"] else "Medium", "Beneish M-score in manipulator zone",
            f"M = {b['m']:.2f} (cut-off -2.22). Drivers: " + (", ".join(f"{k} {v:.2f}" for k, v in drv) or "accruals") + ".",
            "Kore Digital revenue inflation (S3-4)", "Customer concentration; subsidiaries' revenue")
    if ok(r["one_off_share"]) and r["one_off_share"] > 0.25:
        add("Medium", "Profit depends on one-time items", f"One-time items equal {r['one_off_share']:.0%} of pre-tax profit; "
            "recurring earnings used for debt service and PD.", "Frequent one-time gains (S1-2)", "Nature of exceptional items")
    if integ["fired"]["benford"]:
        bf = integ["benford"]
        add("Low", "Benford first-digit test: unusual digit pattern",
            f"KS {bf['ks']:.3f} above cut-off {bf['cutoff']:.3f} (n = {bf['n']}). Informational only: statement line "
            "items are not transaction data, so this shows where to look, not wrongdoing.",
            "Benford's law (S9-12)", "Ask for transaction-level ledgers (sales, payments) and re-test")
    if integ["fired"]["c_score"]:
        add("Medium", "Several accounting red flags together",
            f"Montier C-score {integ['montier']['score']}/6.", "Montier C-score (S9-10)", "Receivables, inventory, depreciation notes")
    v = F.velocity(c, y)
    if ok(v["max"]) and v["max"] > 0.40:
        add("Medium", f"Behavioral velocity spike: {v['driver']}", f"{v['driver']} grew {v['max']:.0%} points faster than revenue.",
            "Zee / Yes Bank (S11-12)", "Purpose of new borrowing / build-up")
    if ok(r["debt_ebitda"]) and r["debt_ebitda"] > 5:
        add("Medium", "High leverage", f"Debt is {r['debt_ebitda']:.1f}x recurring EBITDA.", "Coffee Day debt load (S7-8)",
            "Debt maturity profile")
    if ok(r["cce"]) and r["cce"] < 0.4:
        add("Medium", "Weak cash conversion", f"Only {r['cce']:.0%} of EBITDA becomes operating cash (slide: <40% = major concern).",
            "JPMorgan WC case (S5-6)", "Working-capital build-up")
    if ok(r["growth_gap"]) and r["growth_gap"] > 0.15:
        add("Low", "Growth needs outside money", f"Revenue growth exceeds SGR by {r['growth_gap']:.0%} points.",
            "IGR / SGR (S11-12)", "Funding plan")
    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(out, key=lambda z: order[z["severity"]])

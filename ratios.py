"""Ratio engine. Every ratio from methodology section 3, computed for every year, with
display metadata (formula, course session, traffic-light thresholds)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

import config as C
from data import Company

NAN = float("nan")


def ok(*v):
    return all(x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) for x in v)


def div(a, b):
    return a / b if ok(a, b) and b != 0 else NAN


def avg(a, b):
    return (a + b) / 2 if ok(a, b) else a


@dataclass(frozen=True)
class R:
    key: str
    name: str
    family: str
    formula: str
    session: str
    fmt: str            # pct | x | days | num | cr | months
    good: float | None  # value at/after which it is green
    bad: float | None   # value at/after which it is red (direction inferred)


REG = [
    # ---- Liquidity (Sessions 3-6)
    R("current_ratio", "Current ratio", "Liquidity", "Current assets / Current liabilities", "S3-6", "x", 1.5, 1.0),
    R("quick_ratio", "Quick ratio", "Liquidity", "(CA - Inventory) / CL", "S3-6", "x", 1.0, 0.6),
    R("cash_ratio", "Cash ratio", "Liquidity", "Cash & equivalents / CL", "S3-6", "x", 0.5, 0.1),
    R("weighted_cr", "Time-adjusted current ratio (TACR)", "Liquidity", "(Cash x100% + Receivables x80% + Inventory x40%) / CL", "S5-6", "x", 1.2, 0.8),
    R("dir_days", "Defensive interval (days)", "Liquidity", "(Cash + Receivables) / daily cash expenses", "S3-6", "days", 120, 45),
    R("ocf_ratio", "Operating cash flow ratio", "Liquidity", "CFO / CL", "S3-6", "x", 0.4, 0.15),
    R("cce", "Cash conversion efficiency", "Liquidity", "CFO / EBITDA", "S3-4", "pct", 0.8, 0.4),
    R("wc_days", "Working-capital days", "Liquidity", "(CA - CL) / Sales x 365", "S3-6", "days", 30, 90),
    R("dso", "Receivable days (DSO)", "Liquidity", "Receivables / Sales x 365", "S1-2", "days", 45, 120),
    R("dio", "Inventory days (DIO)", "Liquidity", "Inventory / COGS x 365", "S1-2", "days", 60, 150),
    R("dpo", "Payable days (DPO)", "Liquidity", "Payables / COGS x 365", "S1-2", "days", None, None),
    R("ccc", "Cash conversion cycle", "Liquidity", "DSO + DIO - DPO", "S1-2", "days", 45, 120),
    R("fcf_margin", "Free cash flow margin", "Liquidity", "(CFO - Capex) / Revenue", "S3-4", "pct", 0.05, 0.0),
    R("burn_rate", "Cash burn per month (if burning)", "Liquidity", "-(CFO - Capex) / 12, Rs cr", "S3-4", "cr", None, None),
    R("runway_months", "Cash runway (if burning cash)", "Liquidity", "Cash / monthly cash burn (CFO+capex<0)", "S3-4", "months", 24, 6),
    # ---- Solvency & debt service (Sessions 5-8)
    R("debt_equity", "Debt / Equity", "Solvency", "Total debt / Equity", "S5-8", "x", 1.0, 2.5),
    R("debt_ebitda", "Debt / EBITDA (recurring)", "Solvency", "Total debt / recurring EBITDA", "S5-8", "x", 2.5, 5.0),
    R("debt_ratio", "Debt ratio", "Solvency", "Total liabilities / Total assets", "S3-4", "x", 0.5, 0.8),
    R("debt_assets", "Debt / Assets", "Solvency", "Total debt / Total assets", "S5-6", "pct", 0.3, 0.6),
    R("equity_ratio", "Equity ratio", "Solvency", "Equity / Total assets", "S3-4", "pct", 0.4, 0.15),
    R("icr", "Interest coverage", "Solvency", "Recurring EBIT / Interest", "S5-6", "x", 3.0, 1.5),
    R("dscr", "DSCR (proxy)", "Solvency", "(Recurring EBITDA - tax) / (Interest + current debt)", "S5-6", "x", 1.5, 1.0),
    R("llcr", "LLCR (5-year proxy)", "Solvency", "PV of CFO over 5 yrs at cost of debt / Total debt", "S5-6", "x", 1.3, 1.0),
    R("ffo_tl", "FFO / Total liabilities", "Solvency", "(PAT + D&A - gain on sale) / TL", "S9-10", "pct", 0.25, 0.05),
    R("toe_spread", "Trading on equity (ROE - ROA)", "Solvency", "ROE - ROA", "S5-6", "pct", None, None),
    # ---- Profitability & returns (Sessions 1-2, 7-8)
    R("ebitda_margin", "EBITDA margin (recurring)", "Profitability", "Recurring EBITDA / Revenue", "S1-2", "pct", 0.15, 0.05),
    R("ebit_margin", "EBIT margin", "Profitability", "EBIT / Revenue", "S1-2", "pct", 0.10, 0.02),
    R("npm", "Net profit margin", "Profitability", "PAT / Revenue", "S1-2", "pct", 0.08, 0.0),
    R("interest_burden", "Interest burden", "Profitability", "PBT / EBIT (modified DuPont)", "S1-2", "x", 0.85, 0.5),
    R("tax_burden", "Tax burden", "Profitability", "PAT / PBT (modified DuPont)", "S1-2", "x", None, None),
    R("ato", "Asset turnover", "Profitability", "Revenue / Avg total assets", "S1-2", "x", None, None),
    R("em", "Equity multiplier", "Profitability", "Avg total assets / Avg equity", "S1-2", "x", None, None),
    R("roe", "ROE", "Profitability", "PAT / Avg equity = NPM x ATO x EM", "S1-2", "pct", 0.15, 0.05),
    R("roa", "ROA", "Profitability", "PAT / Avg total assets", "S1-2", "pct", 0.06, 0.01),
    R("roce", "ROCE", "Profitability", "EBIT / (Equity + Debt)", "S7-8", "pct", 0.15, 0.08),
    R("roic", "ROIC", "Profitability", "NOPAT / Avg (Equity + Debt - Cash)", "S7-8", "pct", 0.15, 0.06),
    R("core_share", "Operating share of PBT", "Profitability", "Operating income / PBT", "S1-2", "pct", 0.85, 0.6),
    # ---- Earnings quality (Sessions 7-8)
    R("sloan", "Sloan ratio", "Earnings quality", "(PAT - CFO) / Avg total assets", "S7-8", "pct", 0.05, 0.10),
    R("bs_accrual", "Balance-sheet accrual ratio", "Earnings quality", "Change in NOA / Avg NOA", "S7-8", "pct", 0.10, 0.25),
    R("cf_accrual", "Cash-flow accrual ratio", "Earnings quality", "[PAT - (CFO + CFI)] / Avg NOA", "S7-8", "pct", 0.05, 0.25),
    R("cfo_pat", "CFO / PAT", "Earnings quality", "CFO / PAT", "S7-8", "x", 1.0, 0.5),
    R("ffo_cfo_gap", "FFO not converted to cash", "Earnings quality", "(FFO - CFO) / FFO", "S9-10", "pct", 0.1, 0.5),
    R("one_off_share", "One-time items / PBT", "Earnings quality", "Unusual items / PBT", "S1-2", "pct", 0.05, 0.25),
    # ---- Growth sustainability (Sessions 11-12)
    R("revenue_growth", "Revenue growth", "Growth", "Sales_t / Sales_t-1 - 1", "S11-12", "pct", None, None),
    R("eps_growth", "EPS growth", "Growth", "EPS_t / EPS_t-1 - 1", "S1-2", "pct", None, None),
    R("retention", "Retention ratio", "Growth", "1 - Dividend payout", "S11-12", "pct", None, None),
    R("igr", "Internal growth rate", "Growth", "ROA x (1 - payout)", "S11-12", "pct", None, None),
    R("sgr", "Sustainable growth rate", "Growth", "ROE x (1 - payout)", "S11-12", "pct", None, None),
    R("growth_gap", "Growth above SGR", "Growth", "Revenue growth - SGR", "S11-12", "pct", 0.0, 0.15),
 
    R("pe", "Price / Earnings (P/E)", "Market", "Market cap / PAT (FY-end price)", "S11-12", "x", None, None),
    R("peg", "PEG ratio", "Market", "P/E / EPS growth (%)", "S11-12", "x", 1.0, 2.0),
    R("pegy", "PEGY ratio", "Market", "P/E / (EPS growth % + dividend yield %)", "S11-12", "x", 1.0, 2.0),
    R("p_ocf", "Price / Operating cash flow", "Market", "Market cap / CFO", "S15-16", "x", 10, 25),
    R("div_yield", "Dividend yield", "Market", "Dividends / Market cap", "S11-12", "pct", None, None),
]
REG_BY_KEY = {r.key: r for r in REG}
FAMILIES = ["Liquidity", "Solvency", "Profitability", "Earnings quality", "Growth", "Market"]


def light(key: str, v) -> str:
    """green / amber / red / grey for a value, using the registry thresholds."""
    r = REG_BY_KEY.get(key)
    if r is None or r.good is None or not ok(v):
        return "grey"
    higher_better = r.good > r.bad
    if higher_better:
        return "green" if v >= r.good else ("red" if v <= r.bad else "amber")
    return "green" if v <= r.good else ("red" if v >= r.bad else "amber")


def year_ratios(c: Company, y: int) -> dict:
    f = c.fin
    a = f.loc[y]
    p = f.loc[y - 1] if (y - 1) in f.index else None
    g = (lambda k: p[k]) if p is not None else (lambda k: NAN)
    o: dict = {}
    rev, cl = a.revenue, a.cl
    cash_exp = rev - a.ebitda_norm if ok(rev, a.ebitda_norm) else NAN
    # Liquidity
    o["current_ratio"] = div(a.ca, cl)
    o["quick_ratio"] = div(a.ca - a.inv, cl)
    o["cash_ratio"] = div(a.cash, cl)
    w = C.REALISABLE
    o["weighted_cr"] = div(a.cash * w["cash"] + a.recv * w["receivables"] + a.inv * w["inventory"], cl)
    o["dir_days"] = div(a.cash + a.recv, div(cash_exp, 365))
    o["ocf_ratio"] = div(a.cfo, cl)
    # undefined when recurring EBITDA is ~zero (ratio explodes, e.g. 1,984%)
    o["cce"] = div(a.cfo, a.ebitda_norm) if ok(a.ebitda_norm, rev) and a.ebitda_norm > 0.005 * rev else NAN
    o["wc_days"] = div(a.ca - cl, rev) * 365
    o["dso"] = div(a.recv, rev) * 365
    o["dio"] = div(a.inv, a.cogs) * 365 if a.inv > 0 else NAN
    o["dpo"] = div(a.payables, a.cogs) * 365
    o["ccc"] = o["dso"] + o["dio"] - o["dpo"] if ok(o["dso"], o["dio"], o["dpo"]) else NAN
    fcf = a.cfo - a.capex
    o["fcf"] = fcf
    o["fcf_margin"] = div(fcf, rev)
    o["burn_rate"] = -fcf / 12 / 1e7 if ok(fcf) and fcf < 0 else NAN
    o["runway_months"] = div(a.cash, -fcf / 12) if ok(fcf) and fcf < 0 else NAN
    # Solvency
    eq, debt = a.equity, a.debt
    o["debt_equity"] = div(debt, eq) if eq > 0 else NAN
    o["neg_equity"] = bool(ok(eq) and eq < 0)
    o["debt_ebitda"] = div(debt, a.ebitda_norm) if a.ebitda_norm > 0 else (99.0 if debt > 0 else NAN)
    o["debt_assets"] = div(debt, a.ta)
    o["debt_ratio"] = div(a.tl, a.ta)
    kd = div(a.interest, debt)
    kd = kd if ok(kd) and 0.04 <= kd <= 0.20 else C.LLCR_RATE
    annuity = (1 - (1 + kd) ** -C.LLCR_YEARS) / kd
    o["llcr"] = div(a.cfo * annuity, debt) if debt > 0 and ok(a.cfo) else NAN
    o["equity_ratio"] = div(eq, a.ta)
    o["icr"] = div(a.ebit_core, a.interest) if a.interest > 0 else (99.0 if a.ebit_core > 0 else NAN)
    tax_paid = max(a.tax, 0) if ok(a.tax) else 0
    o["dscr"] = div(a.ebitda_norm - tax_paid, a.interest + a.current_debt) if (a.interest + a.current_debt) > 0 else NAN
    ffo = a.pat_cont + a.dep - a.gain_sale
    o["ffo"] = ffo
    o["ffo_tl"] = div(ffo, a.tl)
    # Profitability & DuPont
    avg_ta, avg_eq = avg(a.ta, g("ta")), avg(eq, g("equity"))
    o["ebitda_margin"] = div(a.ebitda_norm, rev)
    o["ebit_margin"] = div(a.ebit, rev)
    o["npm"] = div(a.pat, rev)
    o["interest_burden"] = div(a.pbt, a.ebit) if a.ebit > 0 else NAN
    o["tax_burden"] = div(a.pat, a.pbt) if a.pbt > 0 else NAN
    o["ato"] = div(rev, avg_ta)
    o["em"] = div(avg_ta, avg_eq) if avg_eq > 0 else NAN
    o["roe"] = div(a.pat, avg_eq) if avg_eq > 0 else NAN
    o["roa"] = div(a.pat, avg_ta)
    o["toe_spread"] = o["roe"] - o["roa"] if ok(o["roe"], o["roa"]) else NAN
    o["roce"] = div(a.ebit, eq + debt) if (eq + debt) > 0 else NAN
    tr = div(a.tax, a.pbt)
    tr = tr if ok(tr) and 0 < tr < 0.45 else C.DEFAULT_TAX_RATE
    o["tax_rate"] = tr
    nopat = a.ebit_core * (1 - tr)
    ic = eq + debt - a.cash
    ic_avg = avg(ic, g("equity") + g("debt") - g("cash"))
    o["nopat"], o["invested_capital"] = nopat, ic
    o["roic"] = div(nopat, ic_avg) if ok(ic_avg) and ic_avg > 0 else NAN
    o["core_share"] = div(a.op_income, a.pbt) if a.pbt > 0 else NAN
    # Earnings quality
    noa = (a.ta - a.cash) - (a.tl - debt)
    noa_p = (g("ta") - g("cash")) - (g("tl") - g("debt"))
    avg_noa = avg(noa, noa_p)
    o["noa"] = noa
    o["sloan"] = div(a.pat_cont - a.cfo, avg_ta)
    o["bs_accrual"] = div(noa - noa_p, avg_noa) if ok(noa_p) and avg_noa > 0 else NAN
    o["cf_accrual"] = div(a.pat_cont - (a.cfo + a.cfi), avg_noa) if ok(avg_noa) and avg_noa > 0 else NAN
    o["cfo_pat"] = div(a.cfo, a.pat_cont) if a.pat_cont > 0 else NAN
    o["ffo_cfo_gap"] = div(ffo - a.cfo, ffo) if ffo > 0 else NAN
    o["one_off_share"] = div(abs(a.one_off), a.pbt) if a.pbt > 0 else (NAN if a.one_off == 0 else 1.0)
    # Growth
    o["revenue_growth"] = div(rev, g("revenue")) - 1 if ok(g("revenue")) and g("revenue") > 0 else NAN
    payout = div(a.dividends, a.pat) if a.pat > 0 else NAN
    payout = min(max(payout, 0), 1) if ok(payout) else NAN
    o["payout"] = payout
    o["retention"] = 1 - payout if ok(payout) else NAN
    eps, eps_p = div(a.pat, a.shares), div(g("pat"), g("shares"))
    o["eps"] = eps
    o["eps_growth"] = div(eps, eps_p) - 1 if ok(eps, eps_p) and eps_p > 0 else NAN
    # Market ratios (Sessions 11-12, 15-16): FY-end price for past years, live price for the latest
    px = c.market.get("fy_end_price", {}).get(int(y), NAN)
    if not ok(px) and int(y) == int(max(f.index)):
        px = c.market.get("price", NAN)
    mcap = px * a.shares if ok(px, a.shares) else NAN
    o["market_cap"] = mcap
    o["pe"] = div(mcap, a.pat) if ok(a.pat) and a.pat > 0 else NAN
    gpct = o["eps_growth"] * 100 if ok(o["eps_growth"]) else NAN
    o["div_yield"] = div(a.dividends, mcap) if ok(a.dividends) else NAN
    o["peg"] = div(o["pe"], gpct) if ok(gpct) and gpct > 0 else NAN
    yld = o["div_yield"] * 100 if ok(o["div_yield"]) else 0.0
    o["pegy"] = div(o["pe"], gpct + yld) if ok(gpct) and gpct + yld > 0 else NAN
    o["p_ocf"] = div(mcap, a.cfo) if ok(a.cfo) and a.cfo > 0 else NAN
    o["igr"] = o["roa"] * (1 - payout) if ok(o["roa"], payout) else NAN
    o["sgr"] = o["roe"] * (1 - payout) if ok(o["roe"], payout) else NAN
    o["growth_gap"] = o["revenue_growth"] - o["sgr"] if ok(o["revenue_growth"], o["sgr"]) else NAN
    return o


def ratio_table(c: Company) -> pd.DataFrame:
    """Rows = ratio keys, columns = fiscal years."""
    return pd.DataFrame({y: year_ratios(c, y) for y in c.fin.index})

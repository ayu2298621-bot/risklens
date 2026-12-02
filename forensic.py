"""Forensic and distress models (Sessions 7-14) and the professor's early-warning signals."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from data import Company
from ratios import avg, div, ok

NAN = float("nan")


# ------------------------------------------------------------------ Beneish ---
def beneish(c: Company, y: int) -> dict:
    f = c.fin
    if (y - 1) not in f.index:
        return {"m": NAN}
    a, p = f.loc[y], f.loc[y - 1]

    def soft(r):
        v = 1 - div(r.ca + r.ppe + r.securities, r.ta)
        return max(0.0, v) if ok(v) else NAN

    sp = soft(p)
    comp = {
        "DSRI": div(div(a.recv, a.revenue), div(p.recv, p.revenue)),
        "GMI": div(div(p.gross_profit, p.revenue), div(a.gross_profit, a.revenue)),
        "AQI": div(soft(a), sp) if ok(sp) and sp >= 0.01 else NAN,
        "SGI": div(a.revenue, p.revenue),
        "DEPI": div(div(p.dep, p.ppe + p.dep), div(a.dep, a.ppe + a.dep)),
        "SGAI": div(div(a.sga, a.revenue), div(p.sga, p.revenue)),
        "LVGI": div(div(a.cl + a.ltd, a.ta), div(p.cl + p.ltd, p.ta)),
        "TATA": div(a.pat_cont - a.cfo, a.ta),
    }
    imputed = [k for k, v in comp.items() if not ok(v)]
    used, capped = {}, []
    for k, v in comp.items():
        v = v if ok(v) else (0.0 if k == "TATA" else 1.0)
        lo, hi = (-0.5, 0.5) if k == "TATA" else (0.25, 4.0)   # winsorise tiny-base explosions
        if v < lo or v > hi:
            capped.append(k)
        used[k] = min(max(v, lo), hi)
    m = (-4.84 + 0.92 * used["DSRI"] + 0.528 * used["GMI"] + 0.404 * used["AQI"] + 0.892 * used["SGI"]
         + 0.115 * used["DEPI"] - 0.172 * used["SGAI"] + 4.679 * used["TATA"] - 0.327 * used["LVGI"])
    return {"m": m if len(imputed) <= 3 else NAN, "components": comp, "imputed": imputed, "capped": capped,
            "flag": ok(m) and m > -2.22}


# ------------------------------------------------------------------ Montier C ---
def montier(c: Company, y: int) -> dict:
    f = c.fin
    if (y - 1) not in f.index:
        return {"score": NAN, "items": {}}
    a, p = f.loc[y], f.loc[y - 1]
    items = {
        "Gap between profit and CFO widening": (a.pat_cont - a.cfo) > (p.pat_cont - p.cfo),
        "Receivable days rising": div(a.recv, a.revenue) > div(p.recv, p.revenue),
        "Inventory days rising": (div(a.inv, a.cogs) > div(p.inv, p.cogs)) if a.inv > 0 else False,
        "Other current assets / revenue rising": (div(a.other_ca, a.revenue) > div(p.other_ca, p.revenue)) if ok(a.other_ca, p.other_ca) else False,
        "Depreciation / gross PPE falling": (div(a.dep, a.gross_ppe) < div(p.dep, p.gross_ppe)) if ok(a.gross_ppe, p.gross_ppe) else False,
        "Total asset growth above 10%": div(a.ta, p.ta) - 1 > 0.10,
    }
    items = {k: bool(v) for k, v in items.items()}
    return {"score": sum(items.values()), "items": items}


# ------------------------------------------------------------------ Piotroski F ---
def piotroski(c: Company, y: int) -> dict:
    f = c.fin
    if (y - 1) not in f.index:
        return {"score": NAN, "items": {}}
    a, p = f.loc[y], f.loc[y - 1]
    items = {
        "Positive net income": a.pat > 0,
        "Positive ROA": div(a.pat, p.ta) > 0,
        "Positive operating cash flow": a.cfo > 0,
        "CFO greater than net income": a.cfo > a.pat,
        "Lower long-term debt / assets": div(a.ltd, a.ta) <= div(p.ltd, p.ta),
        "Higher current ratio": div(a.ca, a.cl) > div(p.ca, p.cl),
        "No new shares issued": a.shares <= p.shares * 1.001 if ok(a.shares, p.shares) else a.share_issue <= 0,
        "Higher gross margin": div(a.gross_profit, a.revenue) > div(p.gross_profit, p.revenue),
        "Higher asset turnover": div(a.revenue, a.ta) > div(p.revenue, p.ta),
    }
    items = {k: bool(v) for k, v in items.items()}
    return {"score": sum(items.values()), "items": items}


# ------------------------------------------------------------------ Benford + KS ---
BENFORD = {d: math.log10(1 + 1 / d) for d in range(1, 10)}


def benford(c: Company, upto: int | None = None) -> dict:
    """Slide procedure: first digits of all reported statement line items, cumulative
    difference vs Benford, KS = max |difference|, cut-off = 1.36 / sqrt(n)."""
    vals = []
    for df in c.raw.values():
        if df is None or df.empty:
            continue
        cols = [col for col in df.columns if upto is None or col.year <= upto]
        for col in cols:  # de-duplicate within a statement-year: subtotals repeat the same figure
            seen = set()
            for v in df[col].to_numpy():
                if pd.notna(v) and abs(v) >= 10 and round(abs(float(v))) not in seen:
                    seen.add(round(abs(float(v))))
                    vals.append(abs(float(v)))
    n = len(vals)
    if n < 50:
        return {"n": n, "ks": NAN, "cutoff": NAN, "flag": False, "actual": {}, "expected": BENFORD}
    digits = [int(str(f"{v:.6e}")[0]) for v in vals]
    counts = pd.Series(digits).value_counts().reindex(range(1, 10), fill_value=0)
    actual = (counts / n).to_dict()
    cum_a = np.cumsum([actual[d] for d in range(1, 10)])
    cum_e = np.cumsum([BENFORD[d] for d in range(1, 10)])
    ks = float(np.max(np.abs(cum_a - cum_e)))
    cutoff = 1.36 / math.sqrt(n)
    return {"n": n, "ks": ks, "cutoff": cutoff, "flag": ks > cutoff, "actual": actual, "expected": BENFORD}


# ------------------------------------------------------------------ REM proxies ---
def rem(c: Company, y: int) -> dict:
    """Simplified Roychowdhury proxies vs the company's own prior-year average (Session 11-12):
    Ab_CFO, Ab_PROD (COGS + change in inventory), Ab_DISX (SG&A + R&D), each scaled by lagged assets.
    Aggregate REM = -Ab_CFO + Ab_PROD - Ab_DISX (slide formula). Positive = income-increasing."""
    f = c.fin
    yrs = [z for z in f.index if z <= y and (z - 1) in f.index]
    if len(yrs) < 2:
        return {"aggregate": NAN}
    rows = {}
    for z in yrs:
        a, p = f.loc[z], f.loc[z - 1]
        rows[z] = {"cfo": div(a.cfo, p.ta), "prod": div(a.cogs + (a.inv - p.inv), p.ta),
                   "disx": div(a.sga + a.rnd, p.ta)}
    df = pd.DataFrame(rows).T
    base = df.loc[[z for z in yrs if z < y]].mean()
    ab = df.loc[y] - base
    agg = -ab["cfo"] + ab["prod"] - ab["disx"] if ab.notna().all() else NAN
    return {"ab_cfo": ab["cfo"], "ab_prod": ab["prod"], "ab_disx": ab["disx"], "aggregate": agg}


# ------------------------------------------------------------------ Professor's signals ---
def velocity(c: Company, y: int) -> dict:
    """Behavioral Velocity Score: excess growth of debt / receivables / inventory / other income
    over revenue growth this year (percentage points)."""
    f = c.fin
    if (y - 1) not in f.index:
        return {"max": NAN, "driver": None, "items": {}}
    a, p = f.loc[y], f.loc[y - 1]
    gr = lambda x, z: div(x, z) - 1 if ok(x, z) and z > 0 else NAN  # noqa: E731
    rg = gr(a.revenue, p.revenue)
    items = {"Debt": gr(a.debt, p.debt), "Receivables": gr(a.recv, p.recv), "Inventory": gr(a.inv, p.inv),
             "Other income": gr(a.other_income, p.other_income)}
    ex = {k: v - rg for k, v in items.items() if ok(v, rg)}
    drv = max(ex, key=ex.get) if ex else None
    return {"max": ex[drv] if drv else NAN, "driver": drv, "items": ex}


def lpr(c: Company, y: int) -> float:
    """Liquidity-to-Profitability Ratio (proxy): 3-year CFO margin / PAT margin = sum CFO / sum PAT."""
    yrs = [z for z in c.fin.index if z <= y][-3:]
    s_pat = c.fin.loc[yrs, "pat_cont"].sum()
    return div(c.fin.loc[yrs, "cfo"].sum(), s_pat) if s_pat > 0 else NAN


def cfo_gap_years(c: Company, y: int) -> int:
    yrs = [z for z in c.fin.index if z <= y][-3:]
    d = c.fin.loc[yrs]
    return int(((d.cfo < 0) & (d.pat > 0)).sum())


# ------------------------------------------------------------------ Distress models ---
def distress(c: Company, y: int, fin_row: pd.Series | None = None, prev_row: pd.Series | None = None) -> dict:
    """Altman, Ohlson, Zmijewski, Springate, Fulmer, KZ. fin_row lets the risk engine pass a
    shocked (scenario) version of year y."""
    f = c.fin
    a = fin_row if fin_row is not None else f.loc[y]
    p = prev_row if prev_row is not None else (f.loc[y - 1] if (y - 1) in f.index else None)
    pv = (lambda k: p[k]) if p is not None else (lambda k: NAN)
    ta, tl, ca, cl = a.ta, a.tl, a.ca, a.cl
    wc = ca - cl
    o: dict = {}
    # Altman
    x1, x2, x3, x5 = div(wc, ta), div(a.re, ta), div(a.ebit_core, ta), div(a.revenue, ta)
    if (c.sector or "") in C.SERVICE_SECTORS:
        x4 = div(a.equity, tl)
        z = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4 if ok(x1, x2, x3, x4) else NAN
        o["altman"], o["altman_model"], o["altman_zone"] = z, "Z'' (non-manufacturing)", _zone(z, 2.60, 1.10)
    else:
        px = c.market.get("fy_end_price", {}).get(int(y), NAN)
        mve = px * a.shares if ok(px, a.shares) else c.market.get("market_cap", NAN)
        x4 = div(mve, tl)
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5 if ok(x1, x2, x3, x4, x5) else NAN
        o["altman"], o["altman_model"], o["altman_zone"] = z, "Z (manufacturing, market value)", _zone(z, 2.99, 1.81)
    # Altman Z' (private-firm version, book equity) shown for every borrower (Session 7-8)
    x4b = div(a.equity, tl)
    zp = 0.717 * x1 + 0.847 * x2 + 3.107 * x3 + 0.420 * x4b + 0.998 * x5 if ok(x1, x2, x3, x4b, x5) else NAN
    o["altman_zp"], o["altman_zp_zone"] = zp, _zone(zp, 2.90, 1.23)
    # Ohlson O -> probability (logistic)
    fx = c.market.get("fx", C.FX_FALLBACK)
    ffo = a.pat_cont + a.dep - a.gain_sale
    dni = div(a.pat - pv("pat"), abs(a.pat) + abs(pv("pat")))
    T = (-1.32 - 0.407 * math.log(max(ta / fx / 1e6 / (C.GNP_PRICE_INDEX / 100), 1e-6)) + 6.03 * div(tl, ta)
         - 1.43 * div(wc, ta) + 0.0757 * div(cl, ca) - 1.72 * (1.0 if tl > ta else 0.0) - 2.37 * div(a.pat_core, ta)
         - 1.83 * div(ffo, tl) + 0.285 * (1.0 if (a.pat < 0 and pv("pat") < 0) else 0.0)
         - 0.521 * (dni if ok(dni) else 0.0))
    o["ohlson_T"] = T
    o["ohlson_p"] = 1 / (1 + math.exp(-T)) if ok(T) else NAN          # 2-year horizon (Ohlson)
    # Zmijewski -> probability (probit)
    X = -4.336 - 4.513 * div(a.pat_core, ta) + 5.679 * div(tl, ta) + 0.004 * div(ca, cl)
    o["zmijewski_X"], o["zmijewski_p"] = X, float(norm.cdf(X)) if ok(X) else NAN
    # Springate
    o["springate"] = (1.03 * x1 + 3.07 * x3 + 0.66 * div(a.pbt, cl) + 0.4 * x5) if ok(x1, x3, x5, div(a.pbt, cl)) else NAN
    # Fulmer H (H < 0 = distress). Tangible assets in USD for the log term [ASSUMPTION on units].
    avg_ta, avg_debt = avg(ta, pv("ta")), avg(a.debt, pv("debt"))
    eq = a.total_equity
    tang_usd = avg(a.tangible_assets, pv("tangible_assets")) / fx
    ebit_int = div(a.ebit_core, a.interest)
    try:
        H = (5.528 * div(avg(a.re, pv("re")), avg_ta) + 0.212 * div(a.revenue, avg_ta) + 0.73 * div(a.ebit_core, eq)
             + 1.27 * div(a.cfo, avg_debt) - 0.12 * div(avg_debt, eq) + 2.335 * div(cl, avg_ta)
             + 0.575 * math.log10(tang_usd) + 1.083 * div(avg(wc, pv("ca") - pv("cl")), avg_debt)
             + 0.894 * (math.log10(ebit_int) if ok(ebit_int) and ebit_int > 0 else -1.0) - 6.075)
    except (ValueError, TypeError, ZeroDivisionError):
        H = NAN
    o["fulmer"] = H if ok(H) and avg_debt > 0 and eq > 0 else NAN
    # Kaplan-Zingales (financing constraint; higher = more constrained). K = lagged PPE.
    K = pv("ppe") if ok(pv("ppe")) and pv("ppe") > 0 else a.ppe
    mcap = c.market.get("market_cap", NAN)
    q = div(mcap + a.total_equity - a.equity - a.dta, a.equity) if a.equity > 0 else NAN
    kz = (-1.001909 * div(a.pat_cont + a.dep, K) + 0.2826389 * q + 3.139193 * div(a.debt, a.debt + a.equity)
          - 39.3678 * div(a.dividends, K) - 1.314759 * div(a.cash, K))
    o["kz"] = kz if ok(kz) and K and K > 0 else NAN
    votes = {
        "Altman": o["altman_zone"] == "Distress",
        "Ohlson (P > 50%)": ok(o["ohlson_p"]) and o["ohlson_p"] > 0.5,
        "Zmijewski (P > 50%)": ok(o["zmijewski_p"]) and o["zmijewski_p"] > 0.5,
        "Springate (< 0.862)": ok(o["springate"]) and o["springate"] < 0.862,
        "Fulmer (H < 0)": ok(o["fulmer"]) and o["fulmer"] < 0,
    }
    o["votes"], o["votes_n"] = votes, int(sum(votes.values()))
    return o


def _zone(v, safe, bad):
    if not ok(v):
        return "n/a"
    return "Safe" if v > safe else ("Distress" if v < bad else "Grey")

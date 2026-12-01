"""EXTENSION (beyond syllabus) models: calibrated PD + implied rating, and market-implied
distance-to-default. Both are switched off in 'Syllabus only' mode.

1. Accounting-implied rating: Altman EM score (= 3.25 + Z'' , Z'' is in Session 7-8) mapped to
   Altman's bond-rating equivalents, then to Indian 1-year default rates (CARE Ratings long-run
   average FY2012-2022; AAA/AA pooled so rates rise monotonically).
2. Market-implied PD: Merton / KMV-style distance-to-default from live market cap and equity
   volatility (the idea behind Moody's EDF).
Calibrated PD = average of the two (when both exist)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

import config as C
from ratios import div, ok

NAN = float("nan")

# Altman EM-score bond rating equivalents (lower bound of each band)
EM_TABLE = [(8.15, "AAA"), (7.60, "AA+"), (7.30, "AA"), (7.00, "AA-"), (6.85, "A+"), (6.65, "A"),
            (6.40, "A-"), (6.25, "BBB+"), (5.85, "BBB"), (5.65, "BBB-"), (5.25, "BB+"), (4.95, "BB"),
            (4.75, "BB-"), (4.50, "B+"), (4.15, "B"), (3.75, "B-"), (3.20, "CCC+"), (2.50, "CCC"),
            (1.75, "CCC-"), (-1e9, "D")]

# 1-year default rates by broad category (CARE Ratings, long-run FY2012-2022; AAA/AA pooled)
DEFAULT_RATE = {"AAA": 0.005, "AA": 0.005, "A": 0.006, "BBB": 0.014, "BB": 0.044, "B": 0.066,
                "C": 0.236, "D": 1.0}
RATING_ORDER = [r for _, r in EM_TABLE]


def broad(r: str) -> str:
    if r == "D":
        return "D"
    if r.startswith("CCC"):
        return "C"
    return r.rstrip("+-")


def em_rating(row) -> dict:
    x1 = div(row.ca - row.cl, row.ta)
    x2 = div(row.re, row.ta)
    x3 = div(row.ebit_core, row.ta)
    x4 = div(row.equity, row.tl)
    if not ok(x1, x2, x3, x4):
        return {"em_score": NAN, "rating": None, "pd": NAN}
    em = 3.25 + 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
    rating = next(r for lo, r in EM_TABLE if em >= lo)
    return {"em_score": em, "rating": rating, "pd": DEFAULT_RATE[broad(rating)]}


def rating_from_pd(pd_: float) -> str:
    """Inverse map for display: the best broad category whose default rate covers the PD."""
    if not ok(pd_):
        return "n/a"
    for cat in ["AAA", "AA", "A", "BBB", "BB", "B", "C"]:
        if pd_ <= DEFAULT_RATE[cat] * 1.5:
            return cat
    return "D"


def merton(equity_value: float, sigma_e: float, debt_face: float, r: float = None, T: float = 1.0) -> dict:
    """Solve V and sigma_V from E = V N(d1) - D e^{-rT} N(d2) and sigma_E E = N(d1) sigma_V V."""
    r = C.RISK_FREE_RATE if r is None else r
    if not ok(equity_value, sigma_e, debt_face) or equity_value <= 0 or sigma_e <= 0:
        return {"dd": NAN, "pd": NAN}
    if debt_face <= 0:
        return {"dd": 10.0, "pd": 0.0, "note": "no debt"}
    V, sv = equity_value + debt_face, sigma_e * equity_value / (equity_value + debt_face)
    for _ in range(200):
        d1 = (math.log(V / debt_face) + (r + 0.5 * sv ** 2) * T) / (sv * math.sqrt(T))
        d2 = d1 - sv * math.sqrt(T)
        V_new = (equity_value + debt_face * math.exp(-r * T) * norm.cdf(d2)) / max(norm.cdf(d1), 1e-9)
        sv_new = sigma_e * equity_value / (max(norm.cdf(d1), 1e-9) * V_new)
        if abs(V_new - V) / V < 1e-7 and abs(sv_new - sv) < 1e-7:
            V, sv = V_new, sv_new
            break
        V, sv = V_new, min(max(sv_new, 1e-4), 3.0)
    dd = (math.log(V / debt_face) + (r - 0.5 * sv ** 2) * T) / (sv * math.sqrt(T))
    return {"dd": dd, "pd": float(norm.cdf(-dd)), "asset_value": V, "asset_vol": sv}


def market_pd(c, y: int) -> dict:
    """Merton PD at fiscal-year end y (uses FY-end price & trailing 1y volatility -> no look-ahead)."""
    close = c.market.get("close")
    close = close.dropna() if close is not None else None
    if close is None or len(close) < 120:
        return {"dd": NAN, "pd": NAN}
    import pandas as pd
    end = pd.Timestamp(f"{y}-03-31", tz=close.index.tz)
    # Use today's price only if this fiscal year ended within the last 15 months; otherwise use
    # prices up to the fiscal year-end (no look-ahead in back-tests).
    recent = (close.index[-1] - end).days <= 456
    s = close if recent else close[close.index <= end]
    if len(s) < 120:
        return {"dd": NAN, "pd": NAN, "note": "not enough price history before this year-end"}
    s = s[s.index >= s.index[-1] - pd.Timedelta(days=365)]
    if len(s) < 120:
        return {"dd": NAN, "pd": NAN}
    sigma = float(np.log(s).diff().std() * math.sqrt(252))
    row = c.fin.loc[y]
    E = float(s.iloc[-1]) * row.shares if ok(row.shares) else NAN
    D = row.current_debt + 0.5 * row.ltd if ok(row.current_debt, row.ltd) else row.debt
    out = merton(E, sigma, D)
    out.update({"equity_value": E, "sigma_e": sigma, "debt_point": D})
    return out


# Distance-to-default -> rating band. Raw N(-DD) understates default risk (Moody's EDF maps DD to
# default rates empirically), so we map DD to bands instead. [ASSUMPTION: illustrative thresholds]
DD_BANDS = [(8.0, "AAA"), (6.0, "AA"), (4.5, "A"), (3.5, "BBB"), (2.5, "BB"), (1.5, "B"), (0.5, "CCC"), (-1e9, "D")]


def rating_from_dd(dd: float):
    return next(r for lo, r in DD_BANDS if dd >= lo) if ok(dd) else None


def calibrated_pd(c, y: int, row=None) -> dict:
    """Blend the accounting-implied rating (Altman EM score) and the market-implied rating (Merton PD
    mapped to the nearest rating category) by averaging their positions on the 20-notch scale, like
    averaging two rating opinions; PD = Indian default rate of the blended rating's category."""
    row = row if row is not None else c.fin.loc[y]
    acc = em_rating(row)
    mkt = market_pd(c, y)
    notches = []
    if acc["rating"]:
        notches.append(RATING_ORDER.index(acc["rating"]))
    mkt_rating = rating_from_dd(mkt.get("dd"))
    if mkt_rating:
        notches.append(RATING_ORDER.index(mkt_rating))
    mkt["rating"] = mkt_rating
    if not notches:
        return {"pd": NAN, "accounting": acc, "market": mkt, "implied_rating": "n/a"}
    blended = RATING_ORDER[int(round(float(np.mean(notches))))]
    return {"pd": DEFAULT_RATE[broad(blended)], "accounting": acc, "market": mkt, "implied_rating": blended}

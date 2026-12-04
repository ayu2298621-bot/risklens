"""Panel-data model lab: Pooled OLS, Fixed Effects, Random Effects,
F-test, Breusch-Pagan LM test, Hausman test and VIF, written with numpy/scipy so the
every step is transparent (no black-box library)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from ratios import ratio_table

# candidate drivers of leverage: (key, label, how it's built)
DRIVERS = {
    "roa": ("Profitability (ROA)", "PAT / average total assets"),
    "tangibility": ("Asset tangibility", "Net PPE / Total assets"),
    "size": ("Size (log total assets)", "ln(Total assets in ₹ cr)"),
    "ato": ("Asset turnover", "Revenue / average total assets"),
    "current_ratio": ("Current ratio", "Current assets / Current liabilities"),
    "revenue_growth": ("Revenue growth", "Sales_t / Sales_t-1 - 1"),
    "icr_log": ("Interest cover (log)", "ln(1 + EBIT / Interest), capped"),
}
TARGETS = {"debt_assets": "Debt / Assets", "debt_equity": "Debt / Equity"}


def build_panel(companies: dict) -> pd.DataFrame:
    """companies: {symbol: Company}. One row per firm-year."""
    rows = []
    for sym, c in companies.items():
        rt = ratio_table(c)
        for y in c.fin.index:
            a = c.fin.loc[y]
            r = rt[y]
            icr = r.get("icr")
            rows.append({
                "firm": sym.replace(".NS", "").replace(".BO", ""), "year": int(y),
                "debt_assets": r.get("debt_assets"), "debt_equity": r.get("debt_equity"),
                "roa": r.get("roa"), "ato": r.get("ato"), "current_ratio": r.get("current_ratio"),
                "revenue_growth": r.get("revenue_growth"),
                "tangibility": a.ppe / a.ta if a.ta and a.ta > 0 and a.ppe == a.ppe else np.nan,
                "size": math.log(a.ta / 1e7) if a.ta and a.ta > 0 else np.nan,
                "icr_log": math.log1p(min(max(icr, 0), 50)) if icr is not None and icr == icr else np.nan,
            })
    df = pd.DataFrame(rows).astype({"year": int})
    return df


def _clean(df: pd.DataFrame, y: str, xs: list[str]) -> pd.DataFrame:
    d = df[["firm", "year", y] + xs].replace([np.inf, -np.inf], np.nan).dropna()
    # winsorise every variable at the 5th/95th percentile so one odd year can't drive the result
    for col in [y] + xs:
        lo, hi = d[col].quantile([0.05, 0.95])
        d[col] = d[col].clip(lo, hi)
    keep = d.groupby("firm")["year"].transform("count") >= 2       # FE needs at least 2 years per firm
    return d[keep].reset_index(drop=True)


def _ols(Y, X):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    e = Y - X @ b
    return b, e, XtX_inv


def _table(names, b, V, dof):
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = np.divide(b, se, out=np.full_like(b, np.nan), where=se > 0)
    p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
    return pd.DataFrame({"coef": b, "se": se, "t": t, "p": p}, index=names)


def vif(d: pd.DataFrame, xs: list[str]) -> pd.Series:
    out = {}
    for x in xs:
        others = [o for o in xs if o != x]
        if not others:
            out[x] = 1.0
            continue
        X = np.column_stack([np.ones(len(d))] + [d[o].values for o in others])
        _, e, _ = _ols(d[x].values, X)
        ss_tot = ((d[x] - d[x].mean()) ** 2).sum()
        r2 = 1 - (e @ e) / ss_tot if ss_tot > 0 else 0
        out[x] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


def run(df: pd.DataFrame, y: str, xs: list[str]) -> dict:
    d = _clean(df, y, xs)
    n, k = len(d), len(xs)
    firms = d["firm"].unique()
    N = len(firms)
    if n < k + N + 2 or N < 3:
        return {"ok": False, "reason": f"Only {n} firm-years from {N} firms after cleaning; need more data for {k} drivers."}
    Y = d[y].values
    Xr = d[xs].values

    # 1. Pooled OLS: every firm treated as a clone
    Xp = np.column_stack([np.ones(n), Xr])
    bp, ep, Ip = _ols(Y, Xp)
    s2p = ep @ ep / (n - k - 1)
    pooled = _table(["const"] + xs, bp, s2p * Ip, n - k - 1)
    r2p = 1 - (ep @ ep) / (((Y - Y.mean()) ** 2).sum())

    # 2. Fixed effects (within): demean by firm, each firm keeps its own 'DNA'
    g = d.groupby("firm")
    Yw = Y - g[y].transform("mean").values
    Xw = Xr - g[xs].transform("mean").values
    bf, ef, If = _ols(Yw, Xw)
    dof_fe = n - N - k
    s2e = ef @ ef / dof_fe
    fe = _table(xs, bf, s2e * If, dof_fe)
    r2w = 1 - (ef @ ef) / (Yw @ Yw) if Yw @ Yw > 0 else np.nan

    # F-test: H0 all firm effects = 0 (pooled is fine)
    F = ((ep @ ep - ef @ ef) / (N - 1)) / (ef @ ef / dof_fe)
    pF = 1 - stats.f.cdf(F, N - 1, dof_fe)

    # Breusch-Pagan LM: H0 variance of random effects = 0
    T_i = g.size().values
    e_sum = pd.Series(ep).groupby(d["firm"].values).sum().values
    LM = n ** 2 / (2 * (T_i ** 2).sum() - 2 * n) * ((e_sum ** 2).sum() / (ep @ ep) - 1) ** 2 if (T_i ** 2).sum() > n else np.nan
    # (Baltagi unbalanced form of the BP statistic)
    pLM = 1 - stats.chi2.cdf(LM, 1) if LM == LM else np.nan

    # 3. Random effects (Swamy-Arora): quasi-demean with theta_i
    Ybar = g[y].transform("mean").values
    Xbar = g[xs].transform("mean").values
    # between regression on firm means
    gb = d.groupby("firm")[[y] + xs].mean()
    Xb = np.column_stack([np.ones(N), gb[xs].values])
    _, eb, _ = _ols(gb[y].values, Xb)
    Tbar = N / (1 / T_i).sum()
    s2u = max(eb @ eb / max(N - k - 1, 1) - s2e / Tbar, 0.0)
    theta_firm = 1 - np.sqrt(s2e / (s2e + T_i * s2u))
    th = pd.Series(theta_firm, index=g.size().index).reindex(d["firm"]).values
    Yq = Y - th * Ybar
    Xq = np.column_stack([1 - th, Xr - th[:, None] * Xbar])
    br, er, Ir = _ols(Yq, Xq)
    s2r = er @ er / (n - k - 1)
    Vr = s2r * Ir
    re = _table(["const"] + xs, br, Vr, n - k - 1)

    # Hausman: H0 firm effects uncorrelated with drivers (RE consistent & efficient)
    bdiff = bf - br[1:]
    Vdiff = s2e * If - Vr[1:, 1:]
    H = float(bdiff @ np.linalg.pinv(Vdiff) @ bdiff)
    H = abs(H)
    pH = 1 - stats.chi2.cdf(H, k)

    # decision flow: F-test, Breusch-Pagan LM, Hausman
    fe_vs_pooled = pF < 0.05
    re_vs_pooled = pLM < 0.05 if pLM == pLM else False
    if fe_vs_pooled and re_vs_pooled:
        final = "Fixed Effects" if pH < 0.05 else "Random Effects"
    elif fe_vs_pooled:
        final = "Fixed Effects"
    elif re_vs_pooled:
        final = "Random Effects"
    else:
        final = "Pooled OLS"
    chosen = {"Pooled OLS": pooled, "Fixed Effects": fe, "Random Effects": re}[final]
    return {
        "ok": True, "n": n, "N": N, "years": sorted(d["year"].unique()), "data": d,
        "pooled": pooled, "fe": fe, "re": re, "r2_pooled": r2p, "r2_within": r2w,
        "tests": {"F": (F, pF, N - 1, dof_fe), "LM": (LM, pLM), "Hausman": (H, pH, k), "theta_mean": float(np.mean(theta_firm))},
        "final": final, "chosen": chosen, "vif": vif(d, xs),
    }

"""Peer comparison + Peer Group Anomaly Index (professor's signal, Session 11-12) and the
peer-relative PD trigger."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf
from yfinance import EquityQuery as Q

from data import fetch
from ratios import ok, year_ratios

PEER_RATIOS = {
    "current_ratio": ("Current ratio", "higher"), "dscr": ("DSCR", "higher"), "icr": ("Interest coverage", "higher"),
    "debt_ebitda": ("Debt / EBITDA", "lower"), "cce": ("CFO / EBITDA", "higher"), "sloan": ("Sloan ratio", "lower"),
    "dso": ("Receivable days", "lower"), "roce": ("ROCE", "higher"), "ebitda_margin": ("EBITDA margin", "higher"),
}


def find_peers(symbol: str, industry: str | None, market_cap: float, n: int = 5) -> list[dict]:
    if not industry:
        return []
    res = yf.screen(Q("and", [Q("eq", ["region", "in"]), Q("eq", ["industry", industry])]),
                    sortField="intradaymarketcap", sortAsc=False, size=60)
    base, seen, out = symbol.split(".")[0], set(), []
    for x in res.get("quotes", []):
        s = x.get("symbol", "")
        root = s.split(".")[0]
        if s.endswith(".NS") and root != base and root not in seen and x.get("marketCap"):
            seen.add(root)
            out.append({"symbol": s, "name": x.get("longName") or x.get("shortName") or s, "market_cap": float(x["marketCap"])})
    if market_cap and market_cap > 0:
        out.sort(key=lambda d: abs(math.log(d["market_cap"]) - math.log(market_cap)))
    return out[:n]


def _peer_row(sym: str, mode: str):
    from risk import assess
    import time
    err = ""
    for attempt in range(2):
        try:
            c = fetch(sym)
            if c.financial_firm:
                return None
            y = int(c.fin.index.max())
            r = year_ratios(c, y)
            a = assess(c, 100, 3, mode=mode)
            row = {"symbol": sym, "name": c.name, "ia_pd": a["scenarios"]["Base"]["ia_pd"], "stage": a["stage"]}
            row.update({k: r.get(k, np.nan) for k in PEER_RATIOS})
            return row
        except Exception as e:  # noqa: BLE001
            err = str(e)[:60]
            time.sleep(3 + 3 * attempt)
    return {"symbol": sym, "_error": err}


def peer_table(symbols: list[str], mode: str) -> tuple[pd.DataFrame, dict]:
    with ThreadPoolExecutor(max_workers=2) as ex:
        rows = [r for r in ex.map(lambda s: _peer_row(s, mode), symbols) if r]
    good = [r for r in rows if "_error" not in r]
    return pd.DataFrame(good), {r["symbol"]: r["_error"] for r in rows if "_error" in r}


def anomaly(company: dict, peers: pd.DataFrame) -> dict:
    """Robust z-score vs peer median (MAD-scaled). Index = mean |z|; |z| > 2 = outlier.
    Also the peer-relative PD trigger: company IA-PD vs peer median."""
    if peers is None or len(peers) < 3:
        return {"index": np.nan, "details": [], "pd_ratio": np.nan}
    det, zs = [], []
    for k, (label, better) in PEER_RATIOS.items():
        v = company.get(k, np.nan)
        col = pd.to_numeric(peers[k], errors="coerce").dropna()
        if not ok(v) or len(col) < 3:
            continue
        med = float(col.median())
        mad = float((col - med).abs().median()) * 1.4826
        scale = mad if mad > 1e-9 else (float(col.std()) or abs(med) or 1.0)
        z = float(np.clip((v - med) / scale, -6, 6))
        zs.append(abs(z))
        verdict = ""
        if abs(z) > 2:
            verdict = "better than peers" if (z > 0) == (better == "higher") else "worse than peers"
        det.append({"key": k, "metric": label, "company": v, "peer_median": med, "z": z, "outlier": abs(z) > 2,
                    "verdict": verdict})
    pd_med = pd.to_numeric(peers["ia_pd"], errors="coerce").median()
    pd_ratio = company.get("ia_pd", np.nan) / pd_med if ok(pd_med) and pd_med > 0 else np.nan
    return {"index": float(np.mean(zs)) if zs else np.nan, "details": det, "pd_ratio": pd_ratio,
            "peer_pd_median": pd_med}

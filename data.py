"""Data layer: search NSE/BSE companies, fetch annual statements + market data from Yahoo
Finance, normalise into one year-by-year table (INR, fiscal years ending March)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

import config as C

NAN = float("nan")

FIELDS = {
    "IS": {
        "revenue": ["Total Revenue", "Operating Revenue"],
        "cogs": ["Cost Of Revenue", "Reconciled Cost Of Revenue"],
        "gross_profit": ["Gross Profit"],
        "sga": ["Selling General And Administration"],
        "rnd": ["Research And Development"],
        "dep": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement"],
        "ebit": ["EBIT"],
        "ebitda": ["EBITDA", "Normalized EBITDA"],
        "ebitda_norm": ["Normalized EBITDA"],
        "op_income": ["Operating Income"],
        "interest": ["Interest Expense", "Interest Expense Non Operating"],
        "interest_income": ["Interest Income", "Interest Income Non Operating"],
        "pbt": ["Pretax Income"],
        "tax": ["Tax Provision"],
        "pat": ["Net Income", "Net Income Common Stockholders"],
        "pat_cont": ["Net Income Continuous Operations", "Net Income From Continuing Operation Net Minority Interest"],
        "unusual": ["Total Unusual Items"],
        "eps": ["Diluted EPS", "Basic EPS"],
    },
    "BS": {
        "ta": ["Total Assets"], "ca": ["Current Assets"], "cl": ["Current Liabilities"],
        "cash": ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
        "recv": ["Accounts Receivable", "Receivables", "Gross Accounts Receivable"],
        "inv": ["Inventory"], "other_ca": ["Other Current Assets"],
        "ppe": ["Net PPE"], "gross_ppe": ["Gross PPE"],
        "intangibles": ["Goodwill And Other Intangible Assets"],
        "securities": ["Investmentin Financial Assets", "Long Term Equity Investment", "Investments And Advances"],
        "dta": ["Non Current Deferred Taxes Assets"],
        "debt": ["Total Debt"],
        "current_debt": ["Current Debt And Capital Lease Obligation", "Current Debt"],
        "ltd": ["Long Term Debt And Capital Lease Obligation", "Long Term Debt"],
        "payables": ["Accounts Payable", "Payables"],
        "tl": ["Total Liabilities Net Minority Interest"],
        "equity": ["Stockholders Equity", "Common Stock Equity"],
        "total_equity": ["Total Equity Gross Minority Interest"],
        "re": ["Retained Earnings"],
        "shares": ["Ordinary Shares Number", "Share Issued"],
    },
    "CF": {
        "cfo": ["Operating Cash Flow"], "cfi": ["Investing Cash Flow"], "cff": ["Financing Cash Flow"],
        "capex": ["Capital Expenditure"], "dividends": ["Cash Dividends Paid"],
        "share_issue": ["Issuance Of Capital Stock", "Common Stock Issuance"],
        "debt_issue": ["Issuance Of Debt"], "debt_repay": ["Repayment Of Debt"],
        "dep_cf": ["Depreciation And Amortization", "Depreciation"],
        "gain_sale": ["Gain Loss On Sale Of PPE"],
    },
}
KEY_ROW = {"IS": "Total Revenue", "BS": "Total Assets", "CF": "Operating Cash Flow"}
ZERO_IF_MISSING = ["recv", "inv", "debt", "current_debt", "ltd", "securities", "dividends", "share_issue",
                   "intangibles", "dta", "rnd", "gain_sale", "unusual", "debt_issue", "debt_repay"]


@dataclass
class Company:
    symbol: str
    name: str
    sector: str | None
    industry: str | None
    fin: pd.DataFrame
    market: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def financial_firm(self) -> bool:
        return (self.sector or "") in C.FINANCIAL_SECTORS

    def upto(self, year: int) -> "Company":
        """Copy restricted to statements up to `year` (back-tests, prior-year staging)."""
        import copy
        c = copy.copy(self)
        c.fin = self.fin.loc[:year]
        return c


def _retry(fn, tries=3, pause=2.0):
    for i in range(tries):
        try:
            return fn()
        except Exception:  # noqa: BLE001  (Yahoo throttling)
            if i == tries - 1:
                raise
            time.sleep(pause * (i + 1))


_SHARED: dict = {}


def _shared(key, loader, ttl=3600):
    hit = _SHARED.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = loader()
    _SHARED[key] = (time.time(), val)
    return val


def search(query: str, limit: int = 8) -> list[dict]:
    res = _retry(lambda: yf.Search(query, max_results=20, news_count=0))
    out = []
    for q in getattr(res, "quotes", []) or []:
        s = q.get("symbol", "")
        if s.endswith((".NS", ".BO")) and q.get("quoteType") == "EQUITY":
            out.append({"symbol": s, "name": q.get("longname") or q.get("shortname") or s,
                        "sector": q.get("sectorDisp") or q.get("sector"),
                        "industry": q.get("industryDisp") or q.get("industry")})
    out.sort(key=lambda d: not d["symbol"].endswith(".NS"))
    return out[:limit]


def _val(df, names, col):
    for n in names:
        if n in df.index:
            v = df.at[n, col]
            if pd.notna(v):
                return float(v)
    return NAN


def normalise(stmts: dict) -> pd.DataFrame:
    rows: dict = {}
    for kind, df in stmts.items():
        if df is None or df.empty:
            continue
        for col in df.columns:
            if KEY_ROW[kind] not in df.index or pd.isna(df.at[KEY_ROW[kind], col]):
                continue
            r = rows.setdefault(int(col.year), {})
            for f, names in FIELDS[kind].items():
                r[f] = _val(df, names, col)
    fin = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    if fin.empty:
        return fin
    for c in ZERO_IF_MISSING:
        if c in fin:
            fin[c] = fin[c].fillna(0.0)
    for c in ["capex", "dividends", "interest", "debt_repay"]:
        fin[c] = fin[c].abs()
    fin["dep"] = fin["dep"].fillna(fin["dep_cf"]).abs()
    fin["gross_profit"] = fin["gross_profit"].fillna(fin["revenue"] - fin["cogs"])
    fin["pat_cont"] = fin["pat_cont"].fillna(fin["pat"])
    fin["ebitda"] = fin["ebitda"].fillna(fin["ebit"] + fin["dep"])
    # Recurring (core) earnings: strip one-time items (Yahoo 'Normalized EBITDA'); used for
    # debt service and default models so a one-off gain cannot make a borrower look safe.
    fin["ebitda_norm"] = fin["ebitda_norm"].fillna(fin["ebitda"])
    one_off = (fin["ebitda"] - fin["ebitda_norm"]).fillna(0.0)
    fin["one_off"] = one_off
    fin["ebit_core"] = fin["ebit"] - one_off
    tr = (fin["tax"] / fin["pbt"]).where((fin["pbt"] > 0) & (fin["tax"] > 0), C.DEFAULT_TAX_RATE).clip(0, 0.4)
    fin["pat_core"] = fin["pat_cont"] - one_off * (1 - tr)
    fin["cash"] = fin["cash"].fillna(0.0)
    fin["total_equity"] = fin["total_equity"].fillna(fin["equity"])
    fin["other_income"] = fin["pbt"] - fin["op_income"] + fin["interest"].fillna(0)
    fin["tangible_assets"] = fin["ta"] - fin["intangibles"]
    return fin


def _beta(hist: pd.DataFrame) -> tuple[float, str]:
    try:
        idx = _shared("nifty", lambda: _retry(lambda: yf.Ticker(C.MARKET_INDEX).history(period="5y"))["Close"])
        s = pd.concat([hist["Close"].tz_localize(None).resample("W-FRI").last(),
                       idx.tz_localize(None).resample("W-FRI").last()], axis=1, keys=["s", "m"]).dropna()
        s = s[s.index >= s.index[-1] - pd.Timedelta(days=730)]
        r = s.pct_change().dropna()
        if len(r) < 40:
            return NAN, "insufficient history"
        b = np.cov(r["s"], r["m"])[0, 1] / np.var(r["m"], ddof=1)
        return float(min(max(b, 0.3), 2.5)), f"2y weekly vs Nifty 50 ({len(r)} weeks)"
    except Exception as e:  # noqa: BLE001
        return NAN, f"beta unavailable ({str(e)[:40]})"


def fx_rate() -> float:
    try:
        return _shared("fx", lambda: float(yf.Ticker(C.FX_TICKER).fast_info["last_price"]) or C.FX_FALLBACK)
    except Exception:  # noqa: BLE001
        return C.FX_FALLBACK


def fetch(symbol: str) -> Company:
    t = yf.Ticker(symbol)
    try:
        info = _retry(lambda: t.info) or {}
    except Exception:  # noqa: BLE001
        info = {}
    stmts = {"IS": _retry(lambda: t.financials), "BS": _retry(lambda: t.balance_sheet),
             "CF": _retry(lambda: t.cashflow)}
    fin = normalise(stmts)
    if fin.empty:
        raise ValueError(f"No annual statements on Yahoo Finance for {symbol}.")
    notes = []
    if not info.get("sector") or not info.get("longName"):
        hit = None
        for q in (symbol, symbol.split(".")[0]):
            try:
                hit = next((h for h in search(q) if h["symbol"] == symbol), None)
            except Exception:  # noqa: BLE001
                hit = None
            if hit:
                break
        if not hit and symbol in C.KNOWN_NAMES:
            nm, sec, ind = C.KNOWN_NAMES[symbol]
            hit = {"name": nm, "sector": sec, "industry": ind}
        if hit:
            info.setdefault("longName", hit["name"])
            info["sector"] = info.get("sector") or hit["sector"]
            info["industry"] = info.get("industry") or hit["industry"]
    if len(fin) < 3:
        notes.append(f"Only {len(fin)} years of statements available.")

    hist = _retry(lambda: t.history(period="5y", auto_adjust=False))
    m: dict = {"price": NAN}
    if not hist.empty:
        close = hist["Close"].dropna()
        m["price"] = float(close.iloc[-1])
        m["close"] = close
        yr = close[close.index >= close.index[-1] - pd.Timedelta(days=365)]
        m["return_1y"] = float(yr.iloc[-1] / yr.iloc[0] - 1)
        m["max_drawdown_1y"] = float((yr / yr.cummax() - 1).min())
        m["volatility_1y"] = float(yr.pct_change().std() * math.sqrt(252))
        m["fy_end_price"] = {}
        for fy in fin.index:
            end = pd.Timestamp(f"{fy}-03-31", tz=close.index.tz)
            s = close[close.index <= end]
            if len(s) and (end - s.index[-1]).days < 15:
                m["fy_end_price"][int(fy)] = float(s.iloc[-1])
        m["beta"], m["beta_note"] = _beta(hist)
    shares = fin["shares"].dropna().iloc[-1] if fin["shares"].notna().any() else NAN
    m["market_cap"] = float(info.get("marketCap") or (m["price"] * shares))
    m["fx"] = fx_rate()
    m["as_of"] = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%d %b %Y %H:%M IST")
    return Company(symbol, info.get("longName") or symbol, info.get("sector"), info.get("industry"),
                   fin, m, stmts, notes)

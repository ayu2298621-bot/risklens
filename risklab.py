"""Risk lab engine: tail-loss simulation, sensitivity of the new metric, year-by-year history,
PD waterfall, expected-loss bridge, class transitions and the syllabus-vs-calibrated comparison."""
from __future__ import annotations

import copy
import threading

import numpy as np
import pandas as pd
from scipy.stats import norm

import config as C
from ratios import ok
from risk import assess

_LOCK = threading.Lock()   # sensitivity runs patch config constants; one at a time


# ------------------------------------------------------------------ tail loss (beyond syllabus)
def basel_rho(p):
    """Basel II IRB asset correlation for corporate exposures (BCBS 2006, para 272)."""
    k = (1 - np.exp(-50 * p)) / (1 - np.exp(-50))
    return 0.12 * k + 0.24 * (1 - k)


def simulate(df: pd.DataFrame, n: int = 20000, seed: int = 7) -> dict:
    """One-factor Gaussian (Vasicek) default simulation: every borrower shares one economy factor Z,
    so bad years bring several defaults together. Base-case 12-month PD and LGD, fixed exposure."""
    # Class 3 borrowers are already impaired: treated as defaulted in every simulated year (Basel: PD = 100%)
    p = np.where(df["stage"].to_numpy() >= 3, 1 - 1e-9, df["ia_pd"].clip(1e-5, 1 - 1e-6).to_numpy(float))
    lgd = df["lgd"].to_numpy(float)
    ead = df["ead_cr"].to_numpy(float)
    rho = basel_rho(p)
    thr = norm.ppf(p)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)[:, None]
    eps = rng.standard_normal((n, len(p)))
    dflt = (np.sqrt(rho) * z + np.sqrt(1 - rho) * eps) < thr
    sev = lgd * ead
    loss = dflt @ sev
    q95, q99, q999 = np.quantile(loss, [0.95, 0.99, 0.999])
    tail = loss >= q99
    contrib = (dflt[tail] * sev).mean(axis=0) if tail.any() else np.zeros(len(p))
    return {"loss": loss, "n": n, "mean": float(loss.mean()), "el_analytic": float((p * sev).sum()),
            "q95": float(q95), "q99": float(q99), "q999": float(q999),
            "ul999": float(q999 - loss.mean()), "n_default_q99": float(np.quantile(dflt.sum(axis=1), 0.99)),
            "contrib": pd.DataFrame({"symbol": df["symbol"].values, "name": df["name"].values, "tail_cr": contrib,
                                     "el_cr": p * sev}).sort_values("tail_cr", ascending=False)}


# ------------------------------------------------------------------ sensitivity of the new metric
def _uplift(key, v):
    def f():
        u = dict(C.INTEGRITY_UPLIFTS)
        u[key] = (v, u[key][1])
        C.INTEGRITY_UPLIFTS = u
    return f


def _setattr(name, v):
    def f():
        setattr(C, name, v)
    return f


def _realisable(key, v):
    def f():
        w = dict(C.REALISABLE)
        w[key] = v
        C.REALISABLE = w
    return f


VARIANTS = [
    # label, (low label, patch), (high label, patch), kind
    ("Beneish uplift (now +0.5)", ("+0.25", _uplift("m_score", 0.25)), ("+1.0", _uplift("m_score", 1.0)), "new metric"),
    ("Cash-gap uplift (now +0.5)", ("+0.25", _uplift("cfo_gap", 0.25)), ("+1.0", _uplift("cfo_gap", 1.0)), "new metric"),
    ("Sloan uplift (now +0.3)", ("+0.15", _uplift("sloan", 0.15)), ("+0.6", _uplift("sloan", 0.6)), "new metric"),
    ("Montier uplift (now +0.3)", ("+0.15", _uplift("c_score", 0.15)), ("+0.6", _uplift("c_score", 0.6)), "new metric"),
    ("Plant recovery in default (now 50%)", ("70%", _setattr("PPE_RECOVERY", 0.70)), ("30%", _setattr("PPE_RECOVERY", 0.30)), "loss given default"),
    ("Inventory realisable (now 40%)", ("60%", _realisable("inventory", 0.60)), ("20%", _realisable("inventory", 0.20)), "loss given default"),
    ("Receivables realisable (now 80%)", ("95%", _realisable("receivables", 0.95)), ("60%", _realisable("receivables", 0.60)), "loss given default"),
    ("Loss-given-default floor (now 10%)", ("5%", _setattr("LGD_FLOOR", 0.05)), ("20%", _setattr("LGD_FLOOR", 0.20)), "loss given default"),
]
SCEN_VARIANTS = [
    ("Severe-scenario weight (now 10%)", "5%", "20%", lambda s, v: _reweight(s, "Severe", v), 0.05, 0.20),
    ("Adverse EBITDA shock (now −20%)", "−10%", "−30%", lambda s, v: _shock(s, "Adverse", v), -0.10, -0.30),
]


def _reweight(s, name, v):
    s = copy.deepcopy(s)
    old = s[name]["weight"]
    s[name]["weight"] = v
    s["Base"]["weight"] = max(0.0, s["Base"]["weight"] + old - v)
    return s


def _shock(s, name, v):
    s = copy.deepcopy(s)
    s[name]["ebitda_shock"] = v
    return s


def _book_el(companies, book, mode, scenarios):
    tot = 0.0
    for sym, ead, ten in book:
        c = companies.get(sym)
        if c is None:
            continue
        a = assess(c, ead, ten, {}, mode=mode, scenarios=scenarios)
        if a.get("applicable"):
            tot += a["ecl"] / 1e7
    return tot


def sensitivity(companies: dict, book: list, mode: str, scenarios: dict) -> tuple[float, pd.DataFrame]:
    """Book expected loss with each assumption moved low and high (everything else unchanged)."""
    with _LOCK:
        saved = (dict(C.INTEGRITY_UPLIFTS), dict(C.REALISABLE), C.PPE_RECOVERY, C.LGD_FLOOR)
        try:
            base = _book_el(companies, book, mode, scenarios)
            rows = []
            for lab, (ll, lp), (hl, hp), kind in VARIANTS:
                vals = []
                for patch in (lp, hp):
                    patch()
                    vals.append(_book_el(companies, book, mode, scenarios))
                    C.INTEGRITY_UPLIFTS, C.REALISABLE, C.PPE_RECOVERY, C.LGD_FLOOR = (dict(saved[0]), dict(saved[1]),
                                                                                       saved[2], saved[3])
                rows.append({"assumption": lab, "kind": kind, "low_label": ll, "high_label": hl, "low": vals[0], "high": vals[1]})
            for lab, ll, hl, fn, lv, hv in SCEN_VARIANTS:
                rows.append({"assumption": lab, "kind": "stress scenario", "low_label": ll, "high_label": hl,
                             "low": _book_el(companies, book, mode, fn(scenarios, lv)),
                             "high": _book_el(companies, book, mode, fn(scenarios, hv))})
        finally:
            C.INTEGRITY_UPLIFTS, C.REALISABLE, C.PPE_RECOVERY, C.LGD_FLOOR = saved
    out = pd.DataFrame(rows)
    out["swing"] = (out["high"] - out["low"]).abs()
    return base, out.sort_values("swing", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ one borrower over time
NICE = {"m_score": "Beneish", "sloan": "Sloan", "c_score": "Montier", "cfo_gap": "Profit without cash", "audit": "Audit issue"}


def history(c, ead, tenor, governance, mode, scenarios) -> pd.DataFrame:
    rows = []
    for y in list(c.fin.index)[1:]:
        try:
            a = assess(c, ead, tenor, governance, year=int(y), mode=mode, scenarios=scenarios)
        except Exception:  # noqa: BLE001
            continue
        if not a.get("applicable"):
            continue
        b = a["scenarios"]["Base"]
        fired = [NICE.get(k, k) for k, v in a["integrity"]["fired"].items() if v and k in C.INTEGRITY_UPLIFTS]
        rows.append({"year": int(y), "base_pd": b["base_pd"], "multiplier": a["integrity"]["multiplier"], "ia_pd": b["ia_pd"],
                     "lgd": b["lgd"], "ecl_cr": a["ecl"] / 1e7, "stage": a["stage"], "warnings": fired,
                     "reason": a["stage_reasons"][0] if a["stage_reasons"] else "", "action": a["action"],
                     "m": a["integrity"]["beneish"]["m"], "z": b["distress"].get("altman")})
    return pd.DataFrame(rows)


def pd_steps(a: dict) -> list[tuple[str, float, str]]:
    """Waterfall steps from base PD to integrity-adjusted PD: (label, value, kind)."""
    b = a["scenarios"]["Base"]
    base = b["base_pd"]
    steps = [("Bankruptcy<br>models", base, "absolute")]
    run = base
    for k, (u, desc) in C.INTEGRITY_UPLIFTS.items():
        if a["integrity"]["fired"].get(k):
            steps.append((f"+ {NICE.get(k, k)}<br>(+{u:.1f}×)", base * u, "relative"))
            run += base * u
    if run > b["ia_pd"] + 1e-9:
        steps.append(("Capped<br>at 100%", b["ia_pd"] - run, "relative"))
    steps.append(("Adjusted<br>probability", b["ia_pd"], "total"))
    return steps


# ------------------------------------------------------------------ book-level views
def bridge(df: pd.DataFrame, top: int = 6) -> tuple[float, list[tuple[str, float]], float]:
    """Expected loss last year → this year, same loans, by borrower (largest movers, rest grouped)."""
    d = df.copy()
    d["prev"] = d["prev_ecl_cr"].where(d["prev_ecl_cr"].notna(), d["ecl_cr"])
    d["delta"] = d["ecl_cr"] - d["prev"]
    d = d.reindex(d["delta"].abs().sort_values(ascending=False).index)
    big = d.head(top)
    rest = d.iloc[top:]["delta"].sum()
    steps = [(n.replace(" Limited", ""), v) for n, v in zip(big["name"], big["delta"])]
    if len(d) > top:
        steps.append((f"{len(d) - top} others", rest))
    return float(d["prev"].sum()), steps, float(d["ecl_cr"].sum())


def transitions(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["prev_stage"].notna()]
    m = pd.crosstab(d["prev_stage"].astype(int), d["stage"].astype(int)).reindex(index=[1, 2, 3], columns=[1, 2, 3], fill_value=0)
    return m


def compare(df_s: pd.DataFrame, df_e: pd.DataFrame) -> pd.DataFrame:
    a = df_s[["symbol", "name", "ead_cr", "ia_pd", "stage", "ecl_cr"]]
    b = df_e[["symbol", "implied_rating", "ia_pd", "stage", "ecl_cr"]]
    m = a.merge(b, on="symbol", suffixes=("_s", "_e"))
    return m.sort_values("ecl_cr_s", ascending=False)

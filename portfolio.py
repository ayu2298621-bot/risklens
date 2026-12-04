"""Portfolio view: run every loan, aggregate ECL, stage split, concentration (HHI), migration."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from data import fetch
from ratios import ok
from risk import assess


def assess_loan(symbol: str, ead_cr: float, tenor: float, governance=None, cache=None, mode: str = "syllabus",
                scenarios=None, fetcher=None):
    try:
        c = cache[symbol] if cache and symbol in cache else (fetcher or fetch)(symbol)
        a = assess(c, ead_cr, tenor, governance, mode=mode, scenarios=scenarios)
        if not a["applicable"]:
            return {"symbol": symbol, "error": "financial company (not scored)"}
        prev_stage, prev_ecl = None, None
        y = a["year"]
        if (y - 2) in c.fin.index:
            ap = assess(c, ead_cr, tenor, governance, year=y - 1, mode=mode, scenarios=scenarios)
            prev_stage, prev_ecl = ap["stage"], ap["ecl"] / 1e7
        b = a["scenarios"]["Base"]
        cal = b["pd_info"].get("calibration", {})
        return {"symbol": symbol, "name": c.name, "implied_rating": cal.get("implied_rating"), "sector": c.sector or "Unknown", "fy": y,
                "ead_cr": ead_cr, "tenor": tenor, "stage": a["stage"], "prev_stage": prev_stage, "prev_ecl_cr": prev_ecl,
                "base_pd": b["base_pd"], "ia_pd": b["ia_pd"], "multiplier": a["integrity"]["multiplier"],
                "lgd": b["lgd"], "ecl_cr": a["ecl"] / 1e7, "ecl_pct": a["ecl_pct"],
                "ecl_severe_cr": a["scenarios"]["Severe"]["ecl"] / 1e7, "action": a["action"],
                "flags_high": sum(f["severity"] == "High" for f in a["flags"]),
                "top_flag": a["flags"][0]["title"] if a["flags"] else "",
                "reason": a["stage_reasons"][0] if a["stage_reasons"] else "",
                "dscr": a["ratios"]["dscr"], "debt_ebitda": a["ratios"]["debt_ebitda"], "_company": c}
    except Exception as e:  # noqa: BLE001
        return {"symbol": symbol, "error": str(e)[:100]}


def run_book(book: list[tuple], workers: int = 2, cache=None, mode: str = "syllabus", scenarios=None,
             fetcher=None) -> tuple[pd.DataFrame, dict]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda t: assess_loan(t[0], t[1], t[2], cache=cache, mode=mode, scenarios=scenarios,
                                                 fetcher=fetcher), book))
    ok_rows = [r for r in rows if "error" not in r]
    failed = {r["symbol"]: r["error"] for r in rows if "error" in r}
    return pd.DataFrame(ok_rows), failed


def summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    ead = df["ead_cr"].sum()
    share = df["ead_cr"] / ead
    sector_share = df.groupby("sector")["ead_cr"].sum() / ead
    ecl = df["ecl_cr"].sum()
    mig = pd.crosstab(df["prev_stage"].fillna(0).astype(int), df["stage"]) if df["prev_stage"].notna().any() else None
    return {
        "ead_cr": ead, "ecl_cr": ecl, "ecl_pct": ecl / ead if ead else float("nan"),
        "ecl_severe_cr": df["ecl_severe_cr"].sum(),
        "stage_ead": df.groupby("stage")["ead_cr"].sum().to_dict(),
        "stage_count": df["stage"].value_counts().to_dict(),
        "hhi_borrower": float((share ** 2).sum() * 10000),
        "hhi_sector": float((sector_share ** 2).sum() * 10000),
        "sector_share": sector_share.sort_values(ascending=False).to_dict(),
        "top_ecl": df.sort_values("ecl_cr", ascending=False).head(5)[["name", "stage", "ecl_cr"]].to_dict("records"),
        "migration": mig,
        "downgrades": df[(df["prev_stage"].notna()) & (df["stage"] > df["prev_stage"])]["name"].tolist(),
        "stage23_share": float(df.loc[df["stage"] >= 2, "ead_cr"].sum() / ead),
        "max_single_share": float(share.max()), "max_single_name": df.loc[share.idxmax(), "name"],
        "max_sector_share": float(sector_share.max()), "max_sector_name": sector_share.idxmax(),
    }


def limit_check(summ: dict, limits: dict) -> list[dict]:
    """Risk-appetite limits: utilisation = actual / limit."""
    rows = [
        ("Single-borrower exposure", summ["max_single_share"], limits["single"], summ["max_single_name"]),
        ("Sector exposure", summ["max_sector_share"], limits["sector"], summ["max_sector_name"]),
        ("Loans on watch or impaired", summ["stage23_share"], limits["stage23"], ""),
        ("Expected loss as % of book", summ["ecl_pct"], limits["ecl"], ""),
    ]
    return [{"limit": n, "actual": a, "cap": c, "utilisation": a / c if c else float("nan"),
             "breach": a > c, "driver": d} for n, a, c, d in rows]

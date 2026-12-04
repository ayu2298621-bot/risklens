"""AI layer (Google Gemini free tier). Rule: the AI never calculates. It receives the engine's
numbers as JSON, explains and connects them, and every number it writes is checked against the
engine (number-check validator). Without a key, deterministic summaries are shown instead."""
from __future__ import annotations

import json
import math
import numbers
import os
import re

import requests

API = "https://generativelanguage.googleapis.com/v1beta"
PREFERRED = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]
_model: dict = {}


def get_key():
    try:
        import streamlit as st
        k = st.secrets.get("GEMINI_API_KEY")
        if k:
            return k
    except Exception:  # noqa: BLE001
        pass
    return os.environ.get("GEMINI_API_KEY")


def _pick_model(key):
    if key in _model:
        return _model[key]
    try:
        r = requests.get(f"{API}/models", params={"pageSize": 200}, headers={"x-goog-api-key": key}, timeout=15)
        r.raise_for_status()
        names = [m["name"].split("/")[-1] for m in r.json().get("models", [])
                 if "generateContent" in m.get("supportedGenerationMethods", [])]
        _model[key + "_all"] = [p for p in PREFERRED if p in names] + sorted(
            n for n in names if "flash" in n and not any(b in n for b in ("image", "tts", "live", "audio", "embedding")))
        pick = next((p for p in PREFERRED if p in names), None)
        if not pick:
            flash = sorted(n for n in names if "flash" in n and not any(b in n for b in ("image", "tts", "live", "audio")))
            pick = flash[0] if flash else PREFERRED[0]
        _model[key] = pick
    except Exception:  # noqa: BLE001
        _model[key] = PREFERRED[0]
    return _model[key]


def generate(prompt: str, system: str, key: str, temperature=0.2, json_mode=False, max_tokens=1500) -> str:
    """Try models in order; fall back on overload (503), retired model (404) or timeout.
    The key travels in a header, never in the URL, so it cannot leak into logs or error text."""
    _pick_model(key)
    order = list(dict.fromkeys([_model[key]] + _model.get(key + "_all", []) + PREFERRED))[:6]
    errors = []
    for m in order:
        gc = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if json_mode:
            gc["responseMimeType"] = "application/json"
        if "lite" not in m:
            gc["thinkingConfig"] = {"thinkingLevel": "low"}
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gc}
        try:
            r = requests.post(f"{API}/models/{m}:generateContent", headers={"x-goog-api-key": key}, json=body, timeout=45)
        except requests.exceptions.RequestException:
            errors.append(f"{m}: timeout")
            continue
        if r.status_code == 400 and "thinking" in r.text.lower():
            gc.pop("thinkingConfig", None)
            r = requests.post(f"{API}/models/{m}:generateContent", headers={"x-goog-api-key": key}, json=body, timeout=45)
        if r.status_code in (404, 500, 503):
            errors.append(f"{m}: {r.status_code}")
            continue
        if r.status_code == 429:
            raise RuntimeError("Free Gemini quota reached - wait a minute and retry.")
        if r.status_code >= 400:
            raise RuntimeError(f"Gemini error {r.status_code}: {r.json().get('error', {}).get('message', '')[:160]}")
        _model[key] = m  # remember the model that worked
        c = r.json().get("candidates", [])
        return "".join(p.get("text", "") for p in (c[0].get("content", {}).get("parts", []) if c else [])).strip()
    raise RuntimeError("All Gemini models busy or unavailable (" + "; ".join(errors) + "). Try again shortly.")


# ------------------------------------------------------------------ context ---
def _r(v, nd=4):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return None if (math.isnan(v) or math.isinf(v)) else round(float(v), nd)
    return v


def borrower_context(a: dict, peer: dict | None = None) -> dict:
    c, r, b = a["company"], a["ratios"], a["scenarios"]["Base"]
    from ratios import REG
    cal = b["pd_info"].get("calibration")
    ctx = {
        "borrower": c.name, "symbol": c.symbol, "sector": c.sector, "fiscal_year": a["year"], "mode": a["mode"],
        "exposure_cr": _r(a["ead"] / 1e7, 1), "tenor_years": a["tenor"],
        "stage": a["stage"], "stage_reasons": a["stage_reasons"], "action": a["action"],
        "base_pd_12m": _r(b["base_pd"]), "integrity_multiplier": _r(a["integrity"]["multiplier"], 2),
        "integrity_adjusted_pd": _r(b["ia_pd"]), "prior_year_ia_pd": _r(a["prev_ia_pd"]),
        "lgd": _r(b["lgd"]), "asset_cover": _r(b["asset_cover"], 2),
        "expected_loss_cr_probability_weighted": _r(a["ecl"] / 1e7, 2),
        "expected_loss_by_scenario_cr": {k: _r(v["ecl"] / 1e7, 2) for k, v in a["scenarios"].items()},
        "integrity_flags_fired": [k for k, v in a["integrity"]["fired"].items() if v],
        "ratios": {x.name: _r(r.get(x.key)) for x in REG if _r(r.get(x.key)) is not None},
        "distress_models": {k: _r(v, 3) for k, v in b["distress"].items() if k in
                            ("altman", "ohlson_p", "zmijewski_p", "springate", "fulmer", "kz")},
        "distress_votes": [k for k, v in b["distress"]["votes"].items() if v],
        "beneish_m": _r(a["integrity"]["beneish"].get("m"), 2), "montier_c": a["integrity"]["montier"].get("score"),
        "piotroski_f": a["piotroski"].get("score"), "benford_ks": _r(a["integrity"]["benford"].get("ks"), 3),
        "benford_cutoff": _r(a["integrity"]["benford"].get("cutoff"), 3),
        "red_flags": [{k: f[k] for k in ("severity", "title", "detail", "case")} for f in a["flags"]],
        "covenants": a["covenants"],
    }
    if cal:
        ctx["implied_rating"] = cal["implied_rating"]
        ctx["accounting_rating_em_score"] = cal["accounting"].get("rating")
        ctx["merton_distance_to_default"] = _r(cal["market"].get("dd"), 2)
    if peer:
        ctx["peers"] = peer
    return ctx


SYSTEM = """You are the head of credit risk at an Indian bank writing for the Risk Management Committee.
RULES: (1) Use ONLY numbers present in the JSON; never compute or estimate new numbers. Decimals such as
0.123 may be written as 12.3%. (2) State nothing about the company that is not in the JSON - no news or
history from memory. (3) Connect the signals: which reinforce each other, which conflict, and what that
means for expected loss and the recommended action. (4) Name the analytical frameworks (DSCR, Sloan ratio,
Beneish M-score, Altman Z, Ohlson O, Benford's law, fraud triangle) and treat cases as analogies, never
accusations. (5) Forensic signals are reasons to investigate, not proof of fraud - say so once.
(6) Write plain English for a busy committee: never print JSON field names or words joined with underscores
(write "high-severity flags", not "high_flags"); write money as "₹938 crore"."""

BORROWER_TASK = """Write a risk-committee note (max 300 words) with these bold headings:
**Recommendation** (stage, action, expected loss)
**Why: the evidence** (3-4 bullets linking ratios, forensic and distress signals)
**What could make it worse** (stress scenario results, weakest ratios)
**Conditions / covenants** (from the covenants list)
**Open questions for the relationship manager** (3 bullets)"""

PORTFOLIO_TASK = """Write a portfolio briefing for the Risk Management Committee (max 300 words), bold headings:
**Headline** (total expected loss and % of book, stage split)
**Where the loss sits** (top contributors, sector/borrower concentration vs limits)
**What changed** (stage migrations / downgrades)
**Act now** (top 3 borrowers and the action for each)
**Stress view** (severe-scenario loss vs base)"""


def borrower_note(ctx, key):
    return generate(BORROWER_TASK + "\n\nDATA:\n" + json.dumps(ctx, default=str), SYSTEM, key)


def portfolio_note(ctx, key):
    return generate(PORTFOLIO_TASK + "\n\nDATA:\n" + json.dumps(ctx, default=str), SYSTEM, key)


def answer(q, ctx, history, key):
    hist = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    return generate(f"DATA:\n{json.dumps(ctx, default=str)}\n\nCHAT:\n{hist}\n\nQUESTION: {q}\nAnswer in under 150 words.",
                    SYSTEM, key, temperature=0.3)


# ------------------------------------------------------------------ news ---
NEWS_SYSTEM = """You classify news headlines for a bank's credit-risk team. For each headline decide whether it is
credit-negative, neutral or credit-positive FOR THE NAMED BORROWER'S ABILITY TO REPAY, and tag a category from:
default/restructuring, rating action, fraud/governance/regulatory, litigation, liquidity/funding, operations,
M&A/capex, results, not-about-borrower, other. If the headline is about a different company, use sentiment
"neutral" and category "not-about-borrower". Judge only from the headline and summary given. Return JSON."""


def fetch_news(symbol: str, n: int = 12) -> list[dict]:
    import yfinance as yf
    out = []
    for item in (yf.Ticker(symbol).news or [])[:n]:
        c = item.get("content", {})
        out.append({"title": c.get("title", ""), "summary": (c.get("summary") or "")[:300],
                    "date": (c.get("pubDate") or "")[:10],
                    "url": (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")})
    return [x for x in out if x["title"]]


def classify_news(borrower: str, items: list[dict], key: str) -> list[dict]:
    if not items:
        return []
    prompt = (f"Borrower: {borrower}\nHeadlines:\n" + json.dumps([{"i": i, "title": x["title"], "summary": x["summary"]}
                                                                for i, x in enumerate(items)])
              + '\nReturn: {"items":[{"i":0,"sentiment":"negative|neutral|positive","category":"...","why":"<=15 words"}]}')
    raw = generate(prompt, NEWS_SYSTEM, key, temperature=0, json_mode=True, max_tokens=1200)
    try:
        data = json.loads(raw)
        rows = data if isinstance(data, list) else data.get("items", [])
        lab = {int(d["i"]): d for d in rows if "i" in d}
    except Exception:  # noqa: BLE001
        lab = {}
    return [{**x, **{k: lab.get(i, {}).get(k, "") for k in ("sentiment", "category", "why")}} for i, x in enumerate(items)]


# ------------------------------------------------------------------ annual report ---
AR_SYSTEM = """You extract facts from an Indian company's annual report text for a credit-risk team.
Quote figures exactly as written; if something is not in the text, return null. Never guess. Return JSON."""
AR_KEYS = ["auditor_name", "audit_opinion (unmodified/qualified/adverse/disclaimer)", "emphasis_of_matter",
           "key_audit_matters (list)", "caro_adverse_remarks (list)", "going_concern_doubt (true/false)",
           "secured_borrowings_current_year_cr (number)", "secured_borrowings_previous_year_cr (number)",
           "unsecured_borrowings_current_year_cr (number)", "unsecured_borrowings_previous_year_cr (number)",
           "advances_and_loans_to_related_parties_cr (number)", "purchases_of_materials_and_stock_in_trade_cr (number)",
           "related_party_transactions_summary",
           "contingent_liabilities", "pledged_promoter_shares", "auditor_change_or_resignation"]
AR_PATTERNS = ["independent auditor", "basis for opinion", "key audit matter", "emphasis of matter", "going concern",
               "companies (auditor's report) order", "caro", "secured", "unsecured", "borrowings",
               "related party", "contingent liabilit", "purchases of stock", "cost of materials consumed", "pledge", "qualified opinion", "adverse opinion"]


def pdf_text(file) -> tuple[str, int]:
    from pypdf import PdfReader
    rd = PdfReader(file)
    pages = []
    for p in rd.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception:  # noqa: BLE001
            pages.append("")
    return "\n".join(pages), len(pages)


def relevant_chunks(text: str, max_chars: int = 60000) -> str:
    """Keep only paragraphs around audit / borrowing / related-party keywords (fits the free tier)."""
    low = text.lower()
    spans = []
    for pat in AR_PATTERNS:
        for m in re.finditer(re.escape(pat), low):
            spans.append((max(0, m.start() - 1500), min(len(text), m.end() + 2500)))
    spans.sort()
    merged = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    out = "\n...\n".join(text[s:e] for s, e in merged)
    return out[:max_chars]


def read_annual_report(text: str, key: str) -> dict:
    prompt = "Extract these fields as JSON keys (snake_case, without the brackets): " + ", ".join(AR_KEYS) + \
             "\n\nANNUAL REPORT EXTRACT:\n" + relevant_chunks(text)
    raw = generate(prompt, AR_SYSTEM, key, temperature=0, json_mode=True, max_tokens=2000)
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001
        return {"error": "Could not parse AI output", "raw": raw[:500]}


# ------------------------------------------------------------------ validator ---
NUM = re.compile(r"(?<![A-Za-z])[-−]?\d[\d,]*\.?\d*")


def _collect(o, out):
    if isinstance(o, dict):
        for v in o.values():
            _collect(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            _collect(v, out)
    elif isinstance(o, bool) or o is None:
        return
    elif isinstance(o, numbers.Number):          # includes numpy ints/floats
        if not math.isnan(float(o)):
            out.append(float(o))
    elif isinstance(o, str):
        for m in NUM.findall(o):
            try:
                out.append(float(m.replace(",", "").replace("−", "-")))
            except ValueError:
                pass


def check_numbers(text: str, ctx: dict) -> dict:
    allowed = []
    _collect(ctx, allowed)
    cands = {v for a in allowed for v in (a, a * 100, abs(a), abs(a) * 100)}
    found, bad = 0, []
    for m in NUM.findall(text):
        s = m.replace(",", "").replace("−", "-").rstrip(".")
        try:
            x = float(s)
        except ValueError:
            continue
        if x.is_integer() and (abs(x) <= 10 or 2000 <= x <= 2035):
            continue
        found += 1
        # tolerance = one unit of the last digit written (allows rounding or truncation, e.g. 12.86 -> 12.8)
        dec = len(s.split(".")[1]) if "." in s else 0
        tol = max(10 ** (-dec) * 1.01, abs(x) * 0.005 if abs(x) >= 100 else 0)
        if not any(abs(abs(x) - c) <= tol for c in cands):
            bad.append(m)
    return {"checked": found, "matched": found - len(bad), "unmatched": bad}


def rule_summary(ctx: dict) -> str:
    L = [f"**{ctx['borrower']}: Stage {ctx['stage']} · {ctx['action']}**",
         f"Integrity-adjusted PD {ctx['integrity_adjusted_pd']:.2%}, LGD {ctx['lgd']:.0%}, "
         f"expected loss ₹{ctx['expected_loss_cr_probability_weighted']} cr on ₹{ctx['exposure_cr']} cr exposure."]
    L += [f"- {r}" for r in ctx["stage_reasons"]]
    L += [f"- {f['severity']}: {f['title']}: {f['detail']}" for f in ctx["red_flags"][:4]]
    L.append("\n_Rule-based summary (add a Gemini API key for the AI risk-committee note)._")
    return "\n".join(L)

"""News radar: find recent headlines about each borrower and label the credit events in them.

Sources: Google News search (India edition) by company name, with Yahoo Finance headlines as a fallback.
Labels: Gemini reads headlines only (no article text) and picks one event type per headline; if the AI is off
or busy, transparent keyword rules do the same job. Severity always comes from the event type, never from the AI,
so the same event is always ranked the same way. News never changes a score by itself: hard events only
suggest ticking the existing audit-issue / default boxes, which the analyst confirms.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

# key: (label, severity, suggested tick or None)
EVENTS = {
    "insolvency":   ("Insolvency / NCLT proceedings", "serious", "default"),
    "default":      ("Default or repayment delay", "serious", "default"),
    "rating_down":  ("Rating downgrade or negative watch", "watch", None),
    "auditor":      ("Auditor resigned or modified opinion", "serious", "audit"),
    "fraud":        ("Fraud or fund-diversion allegation", "serious", None),
    "regulator":    ("Regulator or enforcement action", "serious", None),
    "mgmt_exit":    ("Senior management or director exit", "watch", None),
    "promoter":     ("Promoter pledge or share sale", "watch", None),
    "litigation":   ("Litigation or arbitration", "watch", None),
    "borrowing":    ("Large new borrowing", "info", None),
    "positive":     ("Credit-positive news", "positive", None),
    "routine":      ("Routine / no credit signal", "info", None),
    "not_about":    ("Not about this borrower", "ignore", None),
}
SEV_ORDER = {"serious": 0, "watch": 1, "positive": 2, "info": 3, "ignore": 4}
TICKS = {"default": ("gov_d_", "Borrower has defaulted / rated 'D'"),
         "audit": ("gov_a_", "Qualified/adverse audit opinion or auditor resigned")}

_RULES = [  # first match wins; order matters
    ("insolvency", r"insolvenc|\bnclt\b|\bibc\b|liquidat|bankrupt|resolution professional|\bcirp\b"),
    ("default", r"\bdefault|\bto ['\"‘’]?d['\"‘’]?\b|['\"‘’]d['\"‘’] rating|missed (a |its )?(payment|repayment|interest)|"
                r"delay(s|ed)? in (debt|loan|interest|repayment|servicing)|repayment delay|\bnpa\b|non-performing"),
    ("auditor", r"auditor.{0,30}(resign|quit|steps? down|exit)|(qualified|adverse) (audit )?opinion|disclaimer of opinion|"
                r"(resign|quit).{0,30}auditor"),
    ("fraud", r"fraud|forensic audit|siphon|divert(ed|ing)? funds|fund diversion|diversion of funds|misappropriat|forg(ed|ery)|"
              r"falsif|\bscam\b|embezzl"),
    ("regulator", r"(\bsebi\b|enforcement directorate|\bed\b|\bsfio\b|\bcbi\b|income[- ]tax|\brbi\b|dgca|\btrai\b|\bcci\b|regulator)"
                  r".{0,50}(order|probe|penalt|fine[ds]?\b|\bban|bars|raid|search|notice|attach|investigat|action|summon)|"
                  r"(penalt|fine[ds]? |\bban|raid|probe|summon).{0,40}(\bsebi\b|\bed\b|\bcbi\b|\brbi\b|dgca|regulator)|show[- ]cause"),
    ("rating_down", r"(crisil|icra|care ratings|care edge|india ratings|acuite|brickwork|moody|fitch|s&p|rating).{0,60}"
                    r"(downgrad|negative|non[- ]cooperat)|(downgrad|negative outlook).{0,40}(crisil|icra|care|rating)"),
    ("mgmt_exit", r"(cfo|ceo|chief financial|chief executive|managing director|\bmd\b|director|chairman|company secretary|\bkmp\b)"
                  r".{0,40}(resign|quits?|steps? down|exit)|(resign|quits?|steps? down).{0,40}(cfo|ceo|director|chairman)"),
    ("promoter", r"pledg|promoters?.{0,30}(sell|sold|offload|dilut|stake sale)|(sell|sold|offload).{0,20}promoter"),
    ("litigation", r"lawsuit|\bsues?\b|\bsued\b|arbitration|petition|legal notice|high court|supreme court|tribunal"),
    ("borrowing", r"raises? ₹|raise[sd]? rs|\bncds?\b|bond issue|term loan|borrow|debt raise|\bqip\b|fund ?rais"),
    ("positive", r"upgrad|wins? (an? )?order|bags? (an? )?order|secures? (an? )?order|order win|record (profit|revenue)|"
                 r"profit (rises|jumps|surges|soars)|debt[- ]free|prepa(y|id)|deleverag|stable outlook|turns profitable"),
]
_GENERIC = {"limited", "ltd", "india", "indian", "industries", "energy", "engineering", "infrastructure", "developers",
            "the", "and", "of", "company", "corporation", "enterprises", "international", "airports", "aviation",
            "motors", "passenger", "vehicles", "cement", "steel", "electric", "mobility", "exports", "entertainment"}
ALIASES = {"HINDUNILVR.NS": ["hul"], "TMPV.NS": ["tata motors"], "INDIGO.NS": ["indigo"], "IDEA.NS": ["vodafone idea", "vi "],
           "ZEEL.NS": ["zee"], "OLAELEC.NS": ["ola electric"], "DBL.NS": ["dilip buildcon"], "GMRAIRPORT.NS": ["gmr"]}
UA = {"User-Agent": "Mozilla/5.0 (RiskLens news radar)"}


def clean_name(name: str) -> str:
    n = re.sub(r"\b(limited|ltd\.?)\b", "", name, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" .,")


def _tokens(name: str, sym: str) -> list[str]:
    toks = [t for t in re.findall(r"[a-z0-9]+", clean_name(name).lower()) if t not in _GENERIC and len(t) > 2]
    base = sym.split(".")[0].lower()
    return toks + [base] + ALIASES.get(sym, [])


def fetch_google(name: str, days: int = 60, n: int = 10, timeout: int = 12) -> list[dict]:
    q = f'"{clean_name(name)}" when:{days}d'
    r = requests.get("https://news.google.com/rss/search", timeout=timeout, headers=UA,
                     params={"q": q, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out, seen = [], set()
    for it in root.iter("item"):
        title = re.sub(r"\s+", " ", it.findtext("title") or "").strip()
        src = (it.findtext("source") or "").strip()
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3].strip()
        key = re.sub(r"\W+", "", title.lower())[:80]
        if not title or key in seen:
            continue
        seen.add(key)
        try:
            dt = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:  # noqa: BLE001
            dt = None
        out.append({"title": title, "source": src or "Google News", "date": dt, "url": it.findtext("link") or ""})
    out.sort(key=lambda x: x["date"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
    return out[:n]


def fetch_yahoo(sym: str, n: int = 10) -> list[dict]:
    import yfinance as yf
    out = []
    for item in (yf.Ticker(sym).news or [])[:n]:
        c = item.get("content", {})
        try:
            dt = datetime.fromisoformat((c.get("pubDate") or "").replace("Z", "+00:00"))
        except Exception:  # noqa: BLE001
            dt = None
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or ""
        if c.get("title"):
            out.append({"title": c["title"], "source": (c.get("provider") or {}).get("displayName", "Yahoo Finance"),
                        "date": dt, "url": url})
    return out


def fetch(sym: str, name: str, days: int = 60) -> tuple[list[dict], str]:
    """Headlines for one borrower, newest first, plus which source answered ('' if none did)."""
    try:
        items = fetch_google(name, days)
        if items:
            return items, "Google News"
    except Exception:  # noqa: BLE001
        pass
    try:
        cut = datetime.now(timezone.utc) - timedelta(days=days)
        items = [x for x in fetch_yahoo(sym) if x["date"] is None or x["date"] >= cut]
        return items, ("Yahoo Finance" if items else "")
    except Exception:  # noqa: BLE001
        return [], ""


def rule_label(title: str, name: str, sym: str) -> tuple[str, str]:
    low = " " + title.lower() + " "
    if not any(t in low for t in _tokens(name, sym)):
        return "not_about", "Headline does not name the borrower"
    for typ, pat in _RULES:
        m = re.search(pat, low)
        if m:
            return typ, f"keyword '{m.group(0).strip()}'"
    return "routine", "no credit keyword"


AI_SYSTEM = """You label news headlines for a bank's credit-risk team in India. For each headline pick exactly one event
type for the NAMED BORROWER, judging only from the headline text:
insolvency (NCLT/IBC proceedings, liquidation), default (missed or delayed debt payments, rated D, NPA),
rating_down (downgrade or negative outlook/watch, but not to D), auditor (auditor resigned or modified opinion),
fraud (fraud, fund diversion, forged or falsified documents), regulator (SEBI/RBI/ED/SFIO/CBI/tax action or probe),
mgmt_exit (CFO/CEO/MD/director/company secretary leaves), promoter (promoter pledges or sells shares),
litigation (court case, arbitration, petition), borrowing (raises a large new loan, bonds, NCDs, equity to repay debt),
positive (upgrade, big orders, profit growth, deleveraging), routine (results without stress, products, share-price moves,
anything with no credit signal), not_about (the headline is mainly about a different company, or is a market roundup
or list of many stocks). Also say whether the event is material to the borrower's ability to repay: small fines, routine compliance notices,
consumer disputes and minor staff matters are not material. A rating agency's report or "issuer not cooperating" flag is rating_down, never auditor;
auditor is only for the company's statutory auditor. A broker's sell call or price-target cut is routine.
regulator is only for adverse action against the company (penalty, probe, ban, adverse order); relief, extensions,
approvals and licences are positive or routine. mgmt_exit is only for departures; appointments are routine.
Return JSON only."""


def ai_label(batch: list[dict], key: str) -> dict:
    """batch: [{"id","borrower","title"}] -> {id: (type, why)}. Raises if the AI fails."""
    import ai
    out = {}
    for i in range(0, len(batch), 90):     # one or two calls for a whole book keeps the free quota safe
        chunk = batch[i:i + 90]
        prompt = (json.dumps([{k: x[k] for k in ("id", "borrower", "title")} for x in chunk], ensure_ascii=False)
                  + '\nReturn {"items":[{"id":"...","type":"<one type>","material":true,"why":"<=12 words"}]} with one entry per id.')
        raw = ai.generate(prompt, AI_SYSTEM, key, temperature=0, json_mode=True, max_tokens=6000)
        data = json.loads(raw)
        rows = data if isinstance(data, list) else data.get("items", [])
        for d in rows:
            if d.get("type") in EVENTS and "id" in d:
                out[str(d["id"])] = (d["type"], str(d.get("why", ""))[:120], d.get("material") is not False)
    return out


def _finish(rows: list[dict]) -> list[dict]:
    out = []
    for r0 in rows:
        r = dict(r0)
        r["label"], r["severity"], r["suggests"] = EVENTS[r["type"]]
        if r.get("material") is False and r["severity"] in ("serious", "watch"):   # e.g. a small fine, a consumer dispute
            r["severity"] = "watch" if r["severity"] == "serious" else "info"
            r["suggests"] = None
            r["label"] += " (minor)"
        r["date"] = r["date"].isoformat() if isinstance(r["date"], datetime) else (r["date"] or "")
        out.append(r)
    out.sort(key=lambda r: r["date"], reverse=True)
    out.sort(key=lambda r: SEV_ORDER[r["severity"]])
    return out


def scan(book: list[tuple[str, str]], key: str | None = None, days: int = 60, on_partial=None) -> dict:
    """book: [(symbol, name)]. Returns {"rows", "sources", "labelled_by": "AI"|"rules", "at"}.
    on_partial(result) is called once the keyword-rule labels are ready, before the (slower) AI pass."""
    with ThreadPoolExecutor(max_workers=6) as ex:
        got = list(ex.map(lambda b: fetch(b[0], b[1], days), book))
    rows, sources = [], {}
    for (sym, name), (items, src) in zip(book, got):
        sources[sym] = src
        for j, x in enumerate(items):
            typ, why = rule_label(x["title"], name, sym)
            rows.append({"id": f"{sym}|{j}", "symbol": sym, "borrower": clean_name(name), **x, "type": typ, "why": why,
                         "by": "rules"})
    at = datetime.now(timezone.utc).isoformat(timespec="minutes")
    res = {"rows": _finish(rows), "sources": sources, "labelled_by": "rules", "at": at, "ai_pending": bool(key and rows)}
    if not res["ai_pending"]:
        return res
    if on_partial:
        on_partial(res)
    try:
        lab = ai_label([{"id": r["id"], "borrower": r["borrower"], "title": r["title"]} for r in rows
                        if r["type"] != "not_about"], key)
    except Exception:  # noqa: BLE001
        lab = {}
    for r in rows:
        if r["id"] in lab:
            r["type"], r["why"], r["material"] = lab[r["id"]]
            r["by"] = "AI"
    return {"rows": _finish(rows), "sources": sources, "labelled_by": "AI" if lab else "rules", "at": at, "ai_pending": False}


def days_ago(iso: str) -> int | None:
    if not iso:
        return None
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).days
    except Exception:  # noqa: BLE001
        return None

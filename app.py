"""RiskLens - integrity-adjusted credit-loss monitor for a bank's risk manager.
FSAFA 'Working with AI' project.  Run:  streamlit run app.py"""
from __future__ import annotations

import math
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai
import classviews as CV
import config as C
import report
from calibration import DD_BANDS, DEFAULT_RATE, RATING_ORDER
from data import fetch, search
from peers import PEER_RATIOS, anomaly, find_peers, peer_table
from portfolio import limit_check, run_book, summary
from ratios import FAMILIES, REG, light, ok
from risk import assess

st.set_page_config(page_title="RiskLens · How much can we lose?", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

# =============================================================================== style
GOOD, WARN, SERIOUS, CRIT, BLUE, ORANGE, GREY = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d", "#257de0", "#f47230", "#b8b8b8"
STAGE_COL = {1: GOOD, 2: WARN, 3: CRIT}
STAGE_ICON = {1: "🟢", 2: "🟡", 3: "🔴"}
st.markdown("""<style>
.block-container{padding-top:4.2rem;padding-bottom:3rem;max-width:1400px}
h1,h2,h3{letter-spacing:-.01em}
.sub{color:#5b5b5b;font-size:1rem;margin-top:-.4rem;margin-bottom:.8rem}
.chip{display:inline-block;font-size:.78rem;font-weight:600;padding:2px 10px;border-radius:999px;margin-right:6px}
.syl{background:#e8f1fc;color:#1757ac}
.ext{background:#f1edfd;color:#5236b8}
.guide{background:#f6f9fe;border:1px solid #d7e6fb;border-radius:12px;padding:12px 16px;margin:4px 0 14px}
.guide b{color:#1757ac}
.att{border:1px solid #ececec;border-left:6px solid;border-radius:10px;padding:12px 14px;background:#fff;min-height:205px}
.att .n{font-weight:700;font-size:1.02rem}
.att .m{color:#555;font-size:.86rem;margin:4px 0}
.att .a{font-weight:600;font-size:.88rem;margin-top:6px}
.flag{border-left:4px solid;padding:8px 12px;margin-bottom:8px;background:#fafafa;border-radius:6px}
.s{font-size:.82rem;color:#666}
.verdict{border-radius:12px;padding:14px 18px;font-size:1.02rem;line-height:1.5;margin:6px 0 14px}
div[data-testid="stMetric"]{background:#fff}
div[data-testid="stMetricLabel"] p{font-size:.85rem;color:#555}
</style>""", unsafe_allow_html=True)


def fmt(v, k="num"):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    return {"pct": f"{v * 100:.1f}%", "x": f"{v:.2f}x", "days": f"{v:.0f} d", "months": f"{v:.1f} mo",
            "cr": f"₹{v:,.0f} cr", "int": f"{v:.0f}", "pd": f"{v * 100:.2f}%"}.get(k, f"{v:.2f}")


def chip(text, kind="syl"):
    return f"<span class='chip {kind}'>{text}</span>"


GLOSS = {
    "Expected loss": "The amount we expect to lose on average = chance of default × share of the loan lost if it defaults × amount lent. "
                     "Session 1-2: a risk manager asks 'How much can we lose?' → default rate × loss rate.",
    "Default probability": "Chance the borrower defaults in the next 12 months. RiskLens starts from course models (Ohlson, Zmijewski) "
                           "and raises it when forensic checks say the accounts may flatter the company (integrity multiplier).",
    "Integrity multiplier": "Our new metric. Default models trust the financial statements; if Beneish, Sloan, Montier or cash-flow "
                            "checks say the statements look managed, the default probability is multiplied up (1.0 = no concern).",
    "Loss given default": "Share of the loan we would lose if the borrower defaults, after selling what it owns: cash 100%, "
                          "receivables 80%, inventory 40%, plant 50% (Session 5-6 realisable-value weights).",
    "Stage / risk class": "1 = performing normally · 2 = credit risk has risen, watch closely · 3 = impaired (losses likely). "
                          "Extensions mode uses RBI's Expected Credit Loss stage names.",
    "Severe scenario": "What the loss becomes if profits fall sharply and interest rates rise (set in Loan book & settings).",
    "Limit breach": "A risk-appetite cap the bank set for itself (e.g. no sector above 30% of the book) has been crossed.",
    "Beneish M-score": "Earnings-manipulation score from 8 ratios; above −2.22 = likely manipulator zone (Session 7-8).",
    "Sloan ratio": "Share of profit not backed by cash, scaled by assets; above 10% = risky (Session 7-8).",
    "Altman / Ohlson / Zmijewski": "Bankruptcy-prediction models from the course (Sessions 7-12).",
    "Benford's law": "Tests whether first digits of reported numbers follow the natural pattern; flags where to look, not proof.",
    "DSCR": "Debt-service coverage: can operating cash earnings pay this year's interest and principal? Below 1.0x = no.",
}
STAGE_TXT = {"extended": {1: "Stage 1 · Performing", 2: "Stage 2 · Watch", 3: "Stage 3 · Impaired"},
             "syllabus": {1: "Class 1 · Performing", 2: "Class 2 · Watch", 3: "Class 3 · Impaired"}}


# =============================================================================== state
def init_state():
    ss = st.session_state
    ss.setdefault("book", pd.DataFrame(C.SAMPLE_BOOK, columns=["symbol", "exposure_cr", "tenor_years"]))
    for k, v in {"lim_single": 15, "lim_sector": 30, "lim_stage": 25, "lim_ecl": 3.0, "a_e": -20, "a_r": 200, "s_e": -40,
                 "s_r": 300, "s_h": 20, "w_a": 30, "w_s": 10, "ext": False, "guide": True}.items():
        ss.setdefault(k, v)
    ss.setdefault("watch", {})


init_state()
ss = st.session_state


def mode():
    return "extended" if ss["ext"] else "syllabus"


def limits():
    return {"single": ss.lim_single / 100, "sector": ss.lim_sector / 100, "stage23": ss.lim_stage / 100, "ecl": ss.lim_ecl / 100}


def scen_key():
    w_b = max(0, 100 - ss.w_a - ss.w_s)
    return (("Base", (w_b / 100, 0.0, 0.0, 0.0)), ("Adverse", (ss.w_a / 100, ss.a_e / 100, ss.a_r / 10000, 0.0)),
            ("Severe", (ss.w_s / 100, ss.s_e / 100, ss.s_r / 10000, ss.s_h / 100)))


def scen_dict():
    return {k: dict(zip(["weight", "ebitda_shock", "rate_shock", "collection_haircut"], v)) for k, v in scen_key()}


def book_tuple():
    b = ss.book.dropna()
    return tuple((str(r.symbol).upper().strip(), float(r.exposure_cr), float(r.tenor_years)) for r in b.itertuples())


# =============================================================================== cache
@st.cache_data(ttl=1800, show_spinner=False)
def c_fetch(sym):
    return fetch(sym)


@st.cache_data(ttl=3600, show_spinner=False)
def c_search(q):
    return search(q) if q and len(q) >= 2 else []


@st.cache_data(ttl=1800, show_spinner=False)
def c_book(book: tuple, mode_: str, sk: tuple):
    scen = {k: dict(zip(["weight", "ebitda_shock", "rate_shock", "collection_haircut"], v)) for k, v in sk}
    df, failed = run_book(list(book), workers=3, mode=mode_, scenarios=scen, fetcher=c_fetch)
    return df.drop(columns=["_company"], errors="ignore"), failed, now_ist()


@st.cache_data(ttl=3600, show_spinner=False)
def c_peers(sym, industry, mcap):
    return find_peers(sym, industry, mcap)


@st.cache_data(ttl=1800, show_spinner=False)
def c_peer_table(symbols: tuple, mode_: str):
    return peer_table(list(symbols), mode_)


KEY = ai.get_key()

# =============================================================================== sidebar (global)
with st.sidebar:
    st.markdown("## 🛡️ RiskLens")
    st.caption("Credit-loss monitor for a bank's **risk manager**. One question: *How much can we lose?*")
    st.toggle("Add beyond-syllabus models", key="ext",
              help="Off: only models taught in FSAFA. On: adds a calibrated default probability and implied rating, the "
                   "Merton market model, RBI-style ECL stages, a concentration index and the AI news scan.")
    st.markdown(chip("Syllabus + extensions", "ext") if ss.ext else chip("Syllabus only"), unsafe_allow_html=True)
    st.caption("Changes default probabilities, statuses and expected loss on every page.")
    if not ss.guide:
        if st.button("Show the how-to guide", use_container_width=True, help="Brings the 4-step guide back to the top of Overview"):
            ss.guide = True
            st.toast("The how-to guide is back at the top of Overview.")
    st.divider()
    st.markdown("**Quick glossary**")
    for k in ["Expected loss", "Default probability", "Integrity multiplier", "Loss given default", "Stage / risk class"]:
        with st.popover(k, use_container_width=True):
            st.write(GLOSS[k])
    st.divider()
    st.caption("Live data: Yahoo Finance prices and annual statements. Sample loan amounts are illustrative. "
               "Forensic signals mean *look closer*, not proof of wrongdoing.")


# =============================================================================== helpers
def borrower_sentence(a, md):
    c, b = a["company"], a["scenarios"]["Base"]
    stage = a["stage"]
    head = {1: f"**{c.name}** looks **healthy**.",
            2: f"**{c.name}** needs **close watching**.",
            3: f"**{c.name}** is **in serious trouble**."}[stage]
    why = a["stage_reasons"][0] if stage > 1 else "No significant rise in credit risk"
    flags = [f["title"].lower() for f in a["flags"] if f["severity"] in ("High", "Medium")][:2]
    s = (f"{head} Main reason: {why[0].lower() + why[1:]}. Default probability is **{fmt(b['ia_pd'], 'pd')}**"
         + (f" (was {fmt(a['prev_ia_pd'], 'pd')} a year ago)" if ok(a["prev_ia_pd"]) else "")
         + f"; if it defaults we would lose about **{fmt(b['lgd'], 'pct')}** of the loan. "
         f"Expected loss: **₹{a['ecl'] / 1e7:,.1f} cr** on ₹{a['ead'] / 1e7:,.0f} cr lent.")
    if flags:
        s += f" Watch out for: {'; '.join(flags)}."
    s += f" **Suggested action: {a['action']}.**"
    return s


def md_html(t):
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", t)


def verdict_box(text, stage):
    text = md_html(text)
    bg = {1: "#eefaf0", 2: "#fff8e6", 3: "#fdeeee"}[stage]
    bd = STAGE_COL[stage]
    st.markdown(f"<div class='verdict' style='background:{bg};border:1px solid {bd}55'>{text}</div>", unsafe_allow_html=True)


def plot_style(fig, h=320):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=8, r=8, t=30, b=8), font=dict(size=12),
                      hoverlabel=dict(bgcolor="white"))
    fig.update_yaxes(gridcolor="#eeeeee")
    fig.update_xaxes(gridcolor="#eeeeee")
    return fig


def plain_err(e) -> str:
    """Turn a data-source exception into words a risk manager can act on (H9)."""
    t = str(e)
    if any(k in t for k in ("401", "429", "Crumb", "Too Many", "rate")):
        return "Yahoo Finance is limiting requests right now"
    if any(k in t.lower() for k in ("not found", "404", "no data", "no financial", "delisted", "empty")):
        return "no statements found for this symbol"
    if "timed out" in t.lower() or "timeout" in t.lower():
        return "the data source took too long to answer"
    return "the data source didn't answer"


def now_ist() -> str:
    import datetime as _dt
    return (_dt.datetime.utcnow() + _dt.timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %H:%M IST")


ACTIONS = ["Maintain", "Watch-list: monitor next results closely", "Watch-list: tighten covenants, quarterly review",
           "Reduce limit, demand additional security, forensic review", "Exit / restructure; full lifetime provision"]


def decision_box(sym, name, suggested):
    """Record the credit decision where it is made (walkthrough step 6)."""
    ss.setdefault("decisions", {})
    on_list = sym in ss.watch
    with st.container(border=True):
        st.markdown("**Record your decision**" + (" · ⭐ on the watch-list" if on_list else ""))
        d1, d2, d3 = st.columns([2.2, 2.6, 1.2], vertical_alignment="bottom")
        cur = ss.decisions.get(sym, suggested)
        dec = d1.selectbox("Action on this loan", ACTIONS, index=ACTIONS.index(cur) if cur in ACTIONS else 0, key=f"dec_{sym}",
                           help=f"RiskLens suggests: {suggested}. You can override it; the committee pack records your choice.")
        note = d2.text_input("Note for the committee (optional)", ss.watch.get(sym, ""), key=f"decnote_{sym}",
                             placeholder="e.g. Ask for the restructuring plan before the next review")
        if d3.button("Update watch-list" if on_list else "Add to watch-list", type="primary", use_container_width=True, key=f"decbtn_{sym}"):
            ss.decisions[sym] = dec
            ss.watch = {**ss.watch, sym: note}
            ss[f"dec_msg_{sym}"] = (f"Saved: **{dec}** for {name}. The watch-list now has {len(ss.watch)} borrower{'' if len(ss.watch) == 1 else 's'} and goes "
                                    "into the committee pack on Overview.")
            st.rerun()
        if ss.get(f"dec_msg_{sym}"):
            m1, m2 = st.columns([5, 1.2])
            m1.success(ss[f"dec_msg_{sym}"])
            m2.page_link(PAGES["overview"], label="Committee pack", icon="📄")
        elif dec != suggested:
            st.caption(f"You are overriding the suggestion ({suggested}). Add a note saying why.")


def keep_tick(label, store_key):
    """Checkbox whose value lives in a plain session key, so it survives tabs that are not drawn."""
    wk = f"w_{store_key}"
    st.checkbox(label, value=ss.get(store_key, False), key=wk,
                on_change=lambda: ss.__setitem__(store_key, ss[wk]))


def open_borrower(sym):
    ss["sel_sym"] = sym
    st.switch_page(PAGES["borrower"])


# =============================================================================== PAGE: overview
def page_overview():
    md = mode()
    st.markdown("# How much can we lose on this loan book?")
    st.markdown(f"<div class='sub'>Risk Management Committee view · {len(ss.book)} borrowers · "
                f"{chip('Syllabus + extensions', 'ext') if ss.ext else chip('Syllabus only')}</div>", unsafe_allow_html=True)
    if ss.guide:
        g1, g2 = st.columns([10, 1])
        g1.markdown("<div class='guide'><b>How to use:</b> ① Read the headline numbers and the one-line summary · "
                    "② Act on the borrowers in <b>Needs attention now</b> · ③ Click any row in the register to see the full story · "
                    "④ Change loans, limits or stress tests in <b>Loan book & settings</b>.</div>", unsafe_allow_html=True)
        if g2.button("Got it", help="Hide this guide"):
            ss.guide = False
            st.rerun()

    with st.status("Scoring every borrower on live data…", expanded=False) as stt:
        df, failed, asof = c_book(book_tuple(), md, scen_key())
        stt.update(label=f"Scored {len(df)} of {len(df) + len(failed)} borrowers on live data · as of {asof}", state="complete")
    ss["last_failed"] = {k: plain_err(v) for k, v in failed.items()}
    if failed:
        w1, w2, w3 = st.columns([6, 1.3, 1.7])
        w1.warning(f"Couldn't load {len(failed)} borrower(s): " + "; ".join(f"**{k}**: {v}" for k, v in ss["last_failed"].items())
                   + ". They are left out of every number below.")
        if w2.button("Try again", use_container_width=True):
            c_book.clear()
            st.rerun()
        w3.page_link(PAGES["settings"], label="Fix symbols", icon="⚙️")
    if df.empty:
        st.info("No borrower could be scored, so there is nothing to show yet. Check the symbols in Loan book & settings, "
                "or try again in a minute if Yahoo Finance is limiting requests.")
        st.stop()
    sm = summary(df)
    lc = limit_check(sm, limits())
    n_att = int((df["stage"] >= 2).sum())
    n_breach = sum(x["breach"] for x in lc)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Expected loss", f"₹{sm['ecl_cr']:,.0f} cr", f"{sm['ecl_pct']:.1%} of book", delta_color="off", delta_arrow="off", border=True, help=GLOSS["Expected loss"])
    k2.metric("Severe-case loss", f"₹{sm['ecl_severe_cr']:,.0f} cr",
              f"₹{sm['ecl_severe_cr'] - sm['ecl_cr']:,.0f} cr more", delta_color="inverse", border=True, help=GLOSS["Severe scenario"])
    k3.metric("Loans on watch", f"{n_att} of {len(df)}", f"{sm['stage23_share']:.0%} of money lent", delta_color="off", delta_arrow="off",
              border=True, help=GLOSS["Stage / risk class"])
    k4.metric("Limits breached", f"{n_breach} of {len(lc)}", "within appetite" if not n_breach else "action needed",
              delta_color="normal" if not n_breach else "inverse", border=True, help=GLOSS["Limit breach"])
    k5.metric("Total lent", f"₹{sm['ead_cr']:,.0f} cr", f"{len(df)} borrowers", delta_color="off", delta_arrow="off", border=True)

    top = df.sort_values("ecl_cr", ascending=False)
    worst_sector = max(lc, key=lambda x: x["utilisation"])
    head_stage = 3 if (df["stage"] == 3).any() else (2 if n_att else 1)
    verdict_box(f"On average this book is expected to lose **₹{sm['ecl_cr']:,.0f} crore ({sm['ecl_pct']:.1%} of money lent)**, "
                f"rising to ₹{sm['ecl_severe_cr']:,.0f} crore in a severe downturn. "
                f"**{top.iloc[0]['name']}** alone accounts for {top.iloc[0]['ecl_cr'] / sm['ecl_cr']:.0%} of the expected loss. "
                + (f"{n_breach} of {len(lc)} risk limits are breached; the tightest is *{worst_sector['limit'].lower()}* "
                   f"({worst_sector['actual']:.0%} vs cap {worst_sector['cap']:.0%})." if n_breach else "All risk limits are within appetite."),
                head_stage)

    st.markdown("### Needs attention now")
    att = df[df["stage"] >= 2].sort_values(["stage", "ecl_cr"], ascending=[False, False]).head(3)
    if att.empty:
        st.success("No borrower needs attention right now.")
    else:
        cols = st.columns(3)
        for col, (_, r) in zip(cols, att.iterrows()):
            with col:
                stg = int(r["stage"])
                st.markdown(f"<div class='att' style='border-left-color:{STAGE_COL[stg]}'>"
                            f"<div class='n'>{STAGE_ICON[stg]} {r['name']}</div>"
                            f"<div class='m'>{STAGE_TXT[md][stg]} · expected loss <b>₹{r['ecl_cr']:,.0f} cr</b> on ₹{r['ead_cr']:,.0f} cr</div>"
                            f"<div class='m'>Why: {r['reason'] or r['top_flag']}</div>"
                            f"<div class='a'>→ {r['action']}</div></div>", unsafe_allow_html=True)
                if st.button("Open full analysis", key=f"open_{r['symbol']}", use_container_width=True):
                    open_borrower(r["symbol"])

    st.write("")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("### Where would the loss come from?")
        t10 = top.head(10).iloc[::-1]
        fig = go.Figure(go.Bar(x=t10["ecl_cr"], y=t10["name"].str.replace(" Limited", "", regex=False), orientation="h",
                               marker_color=[STAGE_COL[s] for s in t10["stage"]],
                               text=[f"₹{v:,.0f} cr" for v in t10["ecl_cr"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>Expected loss ₹%{x:,.1f} cr<extra></extra>"))
        fig.update_xaxes(title="Expected loss (₹ crore)", range=[0, float(t10["ecl_cr"].max()) * 1.25])
        fig.update_yaxes(automargin=True)
        st.plotly_chart(plot_style(fig, 380), width="stretch")
        st.caption(f"Top {len(t10)} of {len(top)} borrowers by expected loss. Colour = status: 🟢 performing · 🟡 watch · 🔴 impaired. "
                   "Every borrower is in the register below.")
    with c2:
        st.markdown("### Are we within our risk limits?")
        for x in lc:
            colr = CRIT if x["breach"] else (WARN if x["utilisation"] > 0.8 else GOOD)
            label = "🔴 Breached" if x["breach"] else ("🟡 Close to limit" if x["utilisation"] > 0.8 else "🟢 OK")
            pct = min(x["utilisation"], 1.0) * 100
            st.markdown(f"<div style='margin-bottom:12px'><b>{x['limit']}</b> {('· ' + x['driver']) if x['driver'] else ''}<br>"
                        f"<span class='s'>{x['actual']:.1%} used of {x['cap']:.1%} cap · {label}</span>"
                        f"<div style='height:9px;background:#eee;border-radius:5px;margin-top:5px'>"
                        f"<div style='width:{pct:.0f}%;height:9px;border-radius:5px;background:{colr}'></div></div></div>",
                        unsafe_allow_html=True)
        if ss.ext:
            st.caption(f"Concentration index (HHI): borrowers {sm['hhi_borrower']:,.0f} · sectors {sm['hhi_sector']:,.0f} "
                       "(above 2,500 = highly concentrated) — extension")

    st.markdown("### Borrower register")
    st.caption(f"All {len(top)} borrowers, largest expected loss first. 👆 Click a row to open that borrower's full analysis.")
    reg = top.copy()
    reg["Status"] = [f"{STAGE_ICON[s]} {STAGE_TXT[md][s].split(' · ')[1]}" for s in reg["stage"]]
    reg["Trend"] = [("⬇ worse" if ok(p) and s > p else ("⬆ better" if ok(p) and s < p else "– same")) for s, p in zip(reg["stage"], reg["prev_stage"])]
    view = pd.DataFrame({"Borrower": reg["name"], "Sector": reg["sector"], "Status": reg["Status"], "vs last year": reg["Trend"],
                         **({"Implied rating": reg["implied_rating"]} if ss.ext else {}),
                         "Lent (₹ cr)": reg["ead_cr"], "Default risk": reg["ia_pd"] * 100, "Loss if default": reg["lgd"] * 100,
                         "Expected loss (₹ cr)": reg["ecl_cr"], "Suggested action": reg["action"]})
    sel = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="reg_sel",
                       height=min(36 * (len(view) + 1) + 4, 640),
                       column_config={"Default risk": st.column_config.NumberColumn(format="%.2f%%", help=GLOSS["Default probability"]),
                                      "Loss if default": st.column_config.NumberColumn(format="%.0f%%", help=GLOSS["Loss given default"]),
                                      "Expected loss (₹ cr)": st.column_config.ProgressColumn(format="₹%.1f", min_value=0,
                                                                                               max_value=float(reg["ecl_cr"].max())),
                                      "Lent (₹ cr)": st.column_config.NumberColumn(format="₹%.0f")})
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        open_borrower(reg.iloc[rows[0]]["symbol"])

    with st.expander(f"⭐ Watch-list & review notes · {len(ss.watch)} borrower{'' if len(ss.watch) == 1 else 's'}", expanded=bool(ss.watch)):
        st.caption("Add borrowers here, or with **Record your decision** on each borrower's page.")
        names = dict(zip(reg["name"], reg["symbol"]))
        picked = st.multiselect("Borrowers on the watch-list", list(names),
                                default=[n for n, s in names.items() if s in ss.watch])
        new = {}
        for n in picked:
            dec_ = ss.get("decisions", {}).get(names[n])
            new[names[n]] = st.text_input(f"Note for {n}" + (f" · decision: {dec_}" if dec_ else ""), ss.watch.get(names[n], ""),
                                          key=f"note_{names[n]}")
        ss.watch = new

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("### What changed since last year?")
        if sm["migration"] is not None:
            mg = sm["migration"].copy()
            lbl = {0: "new", 1: "Performing", 2: "Watch", 3: "Impaired"}
            mg.index = [f"was {lbl.get(i, i)}" for i in mg.index]
            mg.columns = [f"now {lbl.get(c, c)}" for c in mg.columns]
            st.dataframe(mg, width="stretch")
        if sm["downgrades"]:
            st.warning("Got worse this year: " + ", ".join(sm["downgrades"]))
        else:
            st.success("No borrower moved to a worse status this year.")
    with m2:
        st.markdown("### Briefing for the committee")
        pctx = {"mode": md, "book_exposure_cr": round(sm["ead_cr"], 1), "expected_loss_cr": round(sm["ecl_cr"], 1),
                "expected_loss_pct_of_book": round(sm["ecl_pct"], 4), "severe_loss_cr": round(sm["ecl_severe_cr"], 1),
                "stage_counts": {str(k): int(v) for k, v in sm["stage_count"].items()}, "stage23_share": round(sm["stage23_share"], 4),
                "downgrades": sm["downgrades"],
                "limits": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in lc],
                "sector_share": {k: round(v, 4) for k, v in sm["sector_share"].items()},
                "borrowers": [{"name": r["name"], "stage": int(r["stage"]), "default_probability": round(r["ia_pd"], 4),
                               "loss_given_default": round(r["lgd"], 3), "expected_loss_cr": round(r["ecl_cr"], 1),
                               "severe_loss_cr": round(r["ecl_severe_cr"], 1), "action": r["action"], "main_reason": r["reason"]}
                              for _, r in top.iterrows()]}
        if st.button("✨ Draft it with AI", type="primary", disabled=not KEY):
            try:
                with st.spinner("Reading the whole book…"):
                    ss["pbrief"] = ai.portfolio_note(pctx, KEY)
            except Exception:  # noqa: BLE001
                st.warning("The AI service didn't answer (it is often busy for a minute). Press the button again to retry.")
        if not KEY:
            st.caption("AI is switched off because no Gemini key is set. Add GEMINI_API_KEY in the app's Secrets to turn it on.")
        if ss.get("pbrief"):
            with st.container(border=True):
                st.markdown(ss["pbrief"])
            chk = ai.check_numbers(ss["pbrief"], pctx)
            (st.warning if chk["unmatched"] else st.success)(
                f"✔ Fact check: {chk['matched']} of {chk['checked']} numbers match the calculations"
                + (f" · not found: {', '.join(chk['unmatched'])}" if chk["unmatched"] else ""))

    st.markdown("### Download the committee pack")
    watch_df = pd.DataFrame([{"symbol": s, "name": dict(zip(df["symbol"], df["name"])).get(s, s),
                              "decision": ss.get("decisions", {}).get(s, dict(zip(df["symbol"], df["action"])).get(s, "")), "note": n}
                             for s, n in ss.watch.items()])
    w_b = max(0, 100 - ss.w_a - ss.w_s)
    assumptions = {"Mode": md, "Scenario weights base/adverse/severe": f"{w_b}/{ss.w_a}/{ss.w_s}",
                   "Adverse": f"EBITDA {ss.a_e}%, +{ss.a_r}bp", "Severe": f"EBITDA {ss.s_e}%, +{ss.s_r}bp, collections -{ss.s_h}%",
                   "Realisable weights": "Cash 100% / Debtors 80% / Stock 40% / PPE 50%",
                   "Integrity uplifts": "; ".join(f"{v[1]} +{v[0]}" for v in C.INTEGRITY_UPLIFTS.values())}
    e1, e2, e3 = st.columns(3)
    e1.download_button("📊 Excel (all tables)", report.excel_pack(df, sm, lc, watch_df, assumptions), "RiskLens_pack.xlsx", use_container_width=True)
    e2.download_button("📄 PDF (for the meeting)", report.pdf_pack(sm, df, lc, watch_df, ss.get("pbrief"), md), "RiskLens_pack.pdf", use_container_width=True)
    e3.download_button("⭐ Watch-list (CSV)", watch_df.to_csv(index=False), "watchlist.csv", disabled=watch_df.empty, use_container_width=True)
    if watch_df.empty:
        e3.caption("Add borrowers to the watch-list above to download it.")


# =============================================================================== PAGE: borrower
def page_borrower():
    md = mode()
    SCEN = scen_dict()
    book = ss.book.dropna()
    st.markdown("# Borrower deep dive")
    with st.container(border=True):
        cA, cB, cC, cD = st.columns([2.2, 2.4, 1, 1])
        q = cA.text_input("🔎 Search any NSE/BSE company", "", placeholder="e.g. Tata Steel, Infosys, Gensol")
        opts = {}
        for r in book.itertuples():
            nm = C.KNOWN_NAMES.get(r.symbol, (r.symbol,))[0].replace(" Limited", "")
            opts[f"⭐ {nm} · {r.symbol} (in loan book)"] = r.symbol
        hits = c_search(q)
        for h in hits:
            opts[f"{h['name']} · {h['symbol']}"] = h["symbol"]
        if q and len(q) >= 2 and not hits:
            cA.caption(f"No listed company matches “{q}”. Try the full name or the NSE symbol.")
        keys = list(opts)
        qp = st.query_params.get("sym")
        if qp and qp not in opts.values():
            opts[f"{qp}"] = qp
            keys = list(opts)
        default_sym = qp or ss.get("sel_sym")
        idx = next((i for i, k in enumerate(keys) if opts[k] == default_sym), 0)
        if q and len(opts) > len(book):
            idx = len(book)
        choice = cB.selectbox("Borrower", keys, index=idx)
        sym = opts[choice]
        ss["sel_sym"] = sym
        st.query_params["sym"] = sym
        rb = book[book.symbol == sym]
        what_if = "What-if amount for this page only. To change the loan book itself, use Loan book & settings."
        ead = cC.number_input("Loan ₹ cr", 1.0, 100000.0, float(rb.exposure_cr.iloc[0]) if len(rb) else 250.0, 50.0, help=what_if)
        ten = cD.number_input("Years left", 1.0, 20.0, float(rb.tenor_years.iloc[0]) if len(rb) else 3.0, 1.0, help=what_if)

    try:
        with st.spinner(f"Fetching live data for {sym}…"):
            comp = c_fetch(sym)
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't load **{sym}**: {plain_err(e)}. Check the symbol, or try again in a minute.")
        if st.button("Try again"):
            st.rerun()
        st.stop()
    gov = {"audit_issue": ss.get(f"gov_a_{sym}", False), "defaulted": ss.get(f"gov_d_{sym}", False)}  # set by keep_tick()
    a = assess(comp, ead, ten, gov, mode=md, scenarios=SCEN)
    if not a["applicable"]:
        st.info(a["reason"])
        st.stop()
    b, r = a["scenarios"]["Base"], a["ratios"]
    cal = b["pd_info"].get("calibration")

    st.markdown(f"## {comp.name}")
    st.markdown(f"<div class='sub'>{comp.sector or ''} · {comp.industry or ''} · {sym} · statements to FY{a['year']} · "
                f"live price ₹{comp.market.get('price', float('nan')):,.1f} · {comp.market.get('as_of', '')}</div>", unsafe_allow_html=True)
    verdict_box(borrower_sentence(a, md), a["stage"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Status", f"{STAGE_ICON[a['stage']]} {STAGE_TXT[md][a['stage']].split(' · ')[0]}", STAGE_TXT[md][a['stage']].split(' · ')[1],
              delta_color="off", delta_arrow="off", border=True, help=GLOSS["Stage / risk class"])
    dlt = (b["ia_pd"] - a["prev_ia_pd"]) * 100 if ok(a["prev_ia_pd"]) else None
    k2.metric("Default probability (12 m)", fmt(b["ia_pd"], "pd"), f"{dlt:+.2f} pts vs last year" if dlt is not None else None,
              delta_color="inverse", border=True, help=GLOSS["Default probability"])
    k3.metric("Loss if it defaults", fmt(b["lgd"], "pct"), f"assets cover debt {fmt(b['asset_cover'], 'x')}", delta_color="off", delta_arrow="off",
              border=True, help=GLOSS["Loss given default"])
    k4.metric("Expected loss", f"₹{a['ecl'] / 1e7:,.1f} cr", f"severe case ₹{a['scenarios']['Severe']['ecl'] / 1e7:,.1f} cr",
              delta_color="off", delta_arrow="off", border=True, help=GLOSS["Expected loss"])

    decision_box(sym, comp.name, a["action"])

    tabs = st.tabs(["📋 Summary", "📐 Ratios", "🧪 Forensic checks", "📉 Default models", "🌪 Stress test", "👥 Peers", "🤖 AI analyst"],
                   key="tab", bind="query-params")

    with tabs[0]:
        if tabs[0].open:
            L, R = st.columns([1.3, 1])
            with L:
                st.markdown("#### Red flags")
                if not a["flags"]:
                    st.success("No red flags triggered.")
                for f in a["flags"]:
                    c_ = {"High": CRIT, "Medium": SERIOUS, "Low": WARN}[f["severity"]]
                    st.markdown(f"<div class='flag' style='border-color:{c_}'><b>{f['severity']} · {f['title']}</b><br>"
                                f"<span class='s'>{f['detail']}</span><br><span class='s'>📚 Like: {f['case']} · 🔎 Check: {f['check']}</span></div>",
                                unsafe_allow_html=True)
            with R:
                st.markdown("#### How the default probability was built")
                with st.container(border=True):
                    st.markdown(f"Base probability from {'calibrated rating' if cal else 'Ohlson + Zmijewski models'}: **{fmt(b['base_pd'], 'pd')}**")
                    for k_, (up_, lab) in C.INTEGRITY_UPLIFTS.items():
                        on = a["integrity"]["fired"].get(k_)
                        st.markdown(f"{'🔴' if on else '⚪'} {lab} <span class='s'>(+{up_:.1f})</span>", unsafe_allow_html=True)
                    st.markdown(f"× **integrity multiplier {a['integrity']['multiplier']:.1f}** = **{fmt(b['ia_pd'], 'pd')}**",
                                help=GLOSS["Integrity multiplier"])
                if a["covenants"]:
                    st.markdown("#### Suggested loan conditions (covenants)")
                    for cv in a["covenants"]:
                        st.markdown(f"<div style='border-left:3px solid #2563eb;padding:6px 12px;margin-bottom:8px;background:#f8fafc;border-radius:4px'>"
                                    f"<b>{cv['covenant']}</b>: {cv['test']}<br><span style='font-size:0.85em;color:#475569'>Now: {cv['current']} · {cv['why']}</span></div>",
                                    unsafe_allow_html=True)
                with st.expander("Audit opinion and default (from the annual report)"):
                    keep_tick("Qualified/adverse audit opinion or auditor resigned", f"gov_a_{sym}")
                    keep_tick("Borrower has defaulted / rated 'D'", f"gov_d_{sym}")
                    st.caption("Ticking these updates the score. Use the AI analyst tab to read the annual report for you.")

            st.divider()
            CV.role_lens(a, comp)

    with tabs[1]:
        if tabs[1].open:
            CV.liquidity_diagnostic(a)
            CV.dupont(a)
            st.markdown(f"#### All {len(REG)} ratios by family")
            rt = a["ratio_table"]
            years = list(rt.columns)
            fam = st.segmented_control("Ratio family", FAMILIES, default=FAMILIES[0])
            regs = [x for x in REG if x.family == (fam or FAMILIES[0])]
            rows = []
            for x in regs:
                cur = rt.loc[x.key, years[-1]] if x.key in rt.index else float("nan")
                rows.append({"Signal": {"green": "🟢 Healthy", "amber": "🟡 Borderline", "red": "🔴 Weak", "grey": "⚪ No rule"}[light(x.key, cur)],
                         "Ratio": x.name,
                             **{f"FY{y}": fmt(rt.loc[x.key, y] if x.key in rt.index else float('nan'), x.fmt) for y in years},
                             "How it's calculated": x.formula, "Session": x.session})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=36 * (len(rows) + 1) + 4)
            st.caption("🟢 healthy · 🟡 borderline · 🔴 weak, using thresholds from the course slides where given. Debt-service ratios use "
                       "recurring earnings (one-off gains removed).")
            st.download_button("Download all ratios (CSV)", rt.to_csv(), f"{sym}_ratios.csv")

    with tabs[2]:
        if tabs[2].open:
            integ = a["integrity"]
            f1, f2, f3 = st.columns(3)
            with f1:
                bn = integ["beneish"]
                m_ = bn.get("m")
                st.metric("Beneish M-score", fmt(m_), "manipulator zone" if ok(m_) and m_ > -2.22 else "below −2.22 cut-off",
                          delta_color="inverse" if ok(m_) and m_ > -2.22 else "normal", border=True, help=GLOSS["Beneish M-score"])
                comp_ = bn.get("components", {})
                fig = go.Figure(go.Bar(x=[comp_[k] if ok(comp_[k]) else None for k in comp_], y=list(comp_), orientation="h",
                                       marker_color=BLUE, hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
                fig.add_vline(x=1, line=dict(color="#999", dash="dot"))
                st.plotly_chart(plot_style(fig, 240), width="stretch")
                st.caption("Bars above 1 push the score up.")
            with f2:
                st.metric("Montier C-score", f"{integ['montier']['score']} / 6", "more = more red flags", delta_color="off", delta_arrow="off", border=True)
                for k_, v in integ["montier"]["items"].items():
                    st.markdown(f"{'🔴' if v else '⚪'} {k_}")
                st.metric("Piotroski F-score", f"{a['piotroski']['score']} / 9", "more = stronger", delta_color="off", delta_arrow="off", border=True)
                with st.popover("See the 9 Piotroski tests"):
                    for k_, v in a["piotroski"]["items"].items():
                        st.markdown(f"{'🟢' if v else '⚪'} {k_}")
            with f3:
                bf = integ["benford"]
                st.metric("Benford's law test", "Unusual" if bf.get("flag") else "Normal", f"KS {fmt(bf.get('ks'))} vs cut-off {fmt(bf.get('cutoff'))}",
                          delta_color="off", delta_arrow="off", border=True, help=GLOSS["Benford's law"])
                if bf.get("actual"):
                    fig = go.Figure()
                    fig.add_bar(x=list(range(1, 10)), y=[bf["actual"][d] * 100 for d in range(1, 10)], name="Reported", marker_color=BLUE)
                    fig.add_scatter(x=list(range(1, 10)), y=[bf["expected"][d] * 100 for d in range(1, 10)], name="Benford", mode="lines+markers",
                                    line=dict(color=ORANGE, width=2))
                    fig.update_layout(legend=dict(orientation="h", y=-0.3))
                    fig.update_xaxes(title="first digit")
                    st.plotly_chart(plot_style(fig, 230), width="stretch")
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Real earnings management", fmt(a["rem"].get("aggregate"), "pct"), "above 0 = profit pushed up", delta_color="off", delta_arrow="off",
                      border=True, help="−Ab_CFO + Ab_PROD − Ab_DISX vs the company's own history (Session 11-12)")
            g2.metric("Behavioural velocity", fmt(a["velocity"].get("max"), "pct"), f"fastest: {a['velocity'].get('driver') or '–'}",
                      delta_color="off", delta_arrow="off", border=True, help="How much faster debt/receivables/inventory grew than sales (professor's signal)")
            g3.metric("Cash vs profit (3 yrs)", fmt(a["lpr"], "x"), "below 1 = profit not turning into cash", delta_color="off", delta_arrow="off", border=True,
                      help="Liquidity-to-Profitability Ratio (professor's signal)")
            g4.metric("One-off items", fmt(r["one_off_share"], "pct"), "share of pre-tax profit", delta_color="off", delta_arrow="off", border=True,
                      help="Classification-shifting check (Sessions 1-2, 11-12)")

            st.divider()
            CV.forensic_extras(a, comp, sym)

    with tabs[3]:
        if tabs[3].open:
            d = b["distress"]
            st.markdown(f"**{d['votes_n']} of 5 bankruptcy models say 'danger'**")
            rows = [["Altman " + d["altman_model"], fmt(d["altman"]), d["altman_zone"], "S7-8"],
                    ["Altman Z' (private-firm, book equity)", fmt(d.get("altman_zp")), d.get("altman_zp_zone", "n/a"), "S7-8"],
                    ["Ohlson O (2-year default probability)", fmt(d["ohlson_p"], "pct"), "above 50% = danger", "S9-10"],
                    ["Zmijewski (probability)", fmt(d["zmijewski_p"], "pct"), "above 50% = danger", "S11-12"],
                    ["Springate", fmt(d["springate"]), "below 0.862 = danger", "S11-12"],
                    ["Fulmer H", fmt(d["fulmer"]), "below 0 = danger", "S11-12"],
                    ["Kaplan-Zingales", fmt(d["kz"]), "higher = harder to raise money", "S11-12"]]
            st.dataframe(pd.DataFrame(rows, columns=["Model", "Value", "Rule", "Session"]), hide_index=True, width="stretch")
            if ss.ext and cal:
                st.markdown("**Calibrated rating** " + chip("extension", "ext"), unsafe_allow_html=True)
                x1, x2, x3 = st.columns(3)
                x1.metric("Accounting view (Altman EM)", cal["accounting"].get("rating") or "–", f"score {fmt(cal['accounting']['em_score'])}",
                          delta_color="off", delta_arrow="off", border=True)
                mk = cal["market"]
                x2.metric("Market view (Merton)", mk.get("rating") or "–", f"distance to default {fmt(mk.get('dd'))}", delta_color="off", delta_arrow="off", border=True)
                x3.metric("Blended implied rating", cal["implied_rating"], f"1-yr default rate {fmt(b['base_pd'], 'pd')}", delta_color="off", delta_arrow="off", border=True)
                if cal["accounting"]["rating"] and mk.get("rating"):
                    gap = abs(RATING_ORDER.index(cal["accounting"]["rating"]) - RATING_ORDER.index(mk["rating"]))
                    if gap >= 6:
                        st.warning(f"The accounts and the share price disagree by {gap} rating notches. The market may see support or growth "
                                   "the accounts don't show, or the accounts may be lagging. Worth an analyst's review.")
            tr = []
            for y in list(comp.fin.index)[1:]:
                ay = assess(comp, ead, ten, gov, year=y, mode=md, scenarios=SCEN)
                tr.append({"FY": f"FY{y}", "Before integrity check": ay["scenarios"]["Base"]["base_pd"] * 100,
                           "After integrity check": ay["scenarios"]["Base"]["ia_pd"] * 100, "stage": ay["stage"]})
            trd = pd.DataFrame(tr)
            fig = go.Figure()
            fig.add_scatter(x=trd["FY"], y=trd["Before integrity check"], name="Before integrity check", mode="lines+markers", line=dict(color=GREY, width=2))
            fig.add_scatter(x=trd["FY"], y=trd["After integrity check"], name="After integrity check", mode="lines+markers+text",
                            line=dict(color=BLUE, width=2), text=[STAGE_ICON[s] for s in trd["stage"]], textposition="top center")
            fig.update_layout(title="Default probability over time (each year uses only data available then)", legend=dict(orientation="h", y=-0.25),
                              hovermode="x unified")
            fig.update_yaxes(title="% chance of default in 12 months")
            st.plotly_chart(plot_style(fig, 320), width="stretch")

    with tabs[4]:
        if tabs[4].open:
            st.caption("Each scenario re-runs the ratios, default models and loss. Change the shocks in **Loan book & settings**.")
            sc = a["scenarios"]
            cols = st.columns(3)
            for col, (name, s_) in zip(cols, sc.items()):
                col.metric(f"{name} ({s_['weight']:.0%} weight)", f"₹{s_['ecl'] / 1e7:,.1f} cr",
                           f"default prob. {fmt(s_['ia_pd'], 'pd')} · {s_['distress']['votes_n']}/5 danger votes", delta_color="off", delta_arrow="off", border=True)
            fig = go.Figure(go.Bar(x=list(sc), y=[s_["ecl"] / 1e7 for s_ in sc.values()], marker_color=[GOOD, WARN, CRIT],
                                   text=[f"₹{s_['ecl'] / 1e7:,.1f} cr" for s_ in sc.values()], textposition="outside", cliponaxis=False))
            fig.add_hline(y=a["ecl"] / 1e7, line=dict(color=BLUE, dash="dot"), annotation_text="probability-weighted")
            fig.update_yaxes(title="Expected loss (₹ crore)")
            st.plotly_chart(plot_style(fig, 300), width="stretch")

    with tabs[5]:
        if tabs[5].open:
            try:
                found = c_peers(sym, comp.industry, comp.market.get("market_cap"))
            except Exception:  # noqa: BLE001
                found = []
                st.info("Automatic peer search is busy; add peers by symbol below.")
            st.caption(f"Suggested from the same Yahoo industry ('{comp.industry}'). Remove any that aren't real competitors.")
            extra = st.text_input("Add peers (NSE symbols, comma-separated)", "", placeholder="e.g. JSWSTEEL.NS, SAIL.NS")
            extra_l = [s.strip().upper() for s in extra.split(",") if s.strip()]
            chosen = st.multiselect("Peers", list(dict.fromkeys([p["symbol"] for p in found] + extra_l)),
                                    default=[p["symbol"] for p in found] + extra_l)
            if chosen and (st.button("Compare with peers", type="primary") or ss.get(f"pr_{sym}") == tuple(chosen)):
                ss[f"pr_{sym}"] = tuple(chosen)
                with st.spinner("Scoring peers…"):
                    pt, pfail = c_peer_table(tuple(chosen), md)
                if pfail:
                    st.caption("Couldn't load: " + ", ".join(pfail))
                if not pt.empty:
                    me = {k: r.get(k) for k in PEER_RATIOS}
                    me["ia_pd"] = b["ia_pd"]
                    an = anomaly(me, pt)
                    ss[f"peerctx_{sym}"] = {"anomaly_index": round(an["index"], 2) if ok(an["index"]) else None,
                                            "pd_vs_peer_median": round(an["pd_ratio"], 2) if ok(an["pd_ratio"]) else None,
                                            "outliers": [f"{x['metric']}: {x['verdict']}" for x in an["details"] if x["outlier"]]}
                    p1, p2 = st.columns(2)
                    p1.metric("How unusual vs peers", fmt(an["index"]), "above 1.5 = unusual", delta_color="off", delta_arrow="off", border=True,
                              help="Peer Group Anomaly Index (professor's signal): average distance from the peer median")
                    p2.metric("Default risk vs peers", fmt(an["pd_ratio"], "x"), "2x or more = early warning", delta_color="off", delta_arrow="off", border=True)
                    det = pd.DataFrame(an["details"])
                    if len(det):
                        fm = {x.key: x.fmt for x in REG}
                        det["Company"] = [fmt(v, fm.get(k, "num")) for v, k in zip(det["company"], det["key"])]
                        det["Peer median"] = [fmt(v, fm.get(k, "num")) for v, k in zip(det["peer_median"], det["key"])]
                        det["Verdict"] = [v or "in line" for v in det["verdict"]]
                        st.dataframe(det[["metric", "Company", "Peer median", "Verdict"]].rename(columns={"metric": "Ratio"}),
                                     hide_index=True, width="stretch")

    with tabs[6]:
        if tabs[6].open:
            ctx = ai.borrower_context(a, ss.get(f"peerctx_{sym}"))
            st.caption("The AI only sees RiskLens's own numbers and is not allowed to calculate. Every number it writes is fact-checked.")
            nk = f"note_{sym}_{md}"
            if st.button("✨ Write a risk-committee note", type="primary"):
                if KEY:
                    try:
                        with st.spinner("Drafting…"):
                            ss[nk] = ai.borrower_note(ctx, KEY)
                    except Exception as e:  # noqa: BLE001
                        st.warning("The AI service didn't answer (it is often busy for a minute). Showing the rule-based summary instead; press the button again to retry.")
                        ss[nk] = ai.rule_summary(ctx)
                else:
                    ss[nk] = ai.rule_summary(ctx)
            if nk in ss:
                with st.container(border=True):
                    st.markdown(ss[nk])
                chk = ai.check_numbers(ss[nk], ctx)
                if chk["checked"]:
                    (st.warning if chk["unmatched"] else st.success)(
                        f"✔ Fact check: {chk['matched']} of {chk['checked']} numbers match the calculations"
                        + (f" · not found: {', '.join(chk['unmatched'])}" if chk["unmatched"] else ""))
            n1, n2 = st.columns(2)
            with n1:
                st.markdown("#### 📰 News scan " + chip("extension", "ext"), unsafe_allow_html=True)
                if not ss.ext:
                    st.caption("Turn on extensions in the sidebar to scan recent news.")
                elif st.button("Scan recent headlines"):
                    try:
                        items = ai.fetch_news(sym)
                        lab = ai.classify_news(comp.name, items, KEY) if (items and KEY) else items
                        if not items:
                            st.info("No recent headlines found.")
                        for x in lab:
                            ic = {"negative": "🔴", "positive": "🟢"}.get(x.get("sentiment"), "⚪")
                            st.markdown(f"{ic} **{x['title']}**  \n<span class='s'>{x['date']} · {x.get('category', '')} · {x.get('why', '')}</span>",
                                        unsafe_allow_html=True)
                    except Exception as e:  # noqa: BLE001
                        st.warning("Couldn't fetch headlines right now. Press the button again in a minute.")
            with n2:
                st.markdown("#### 📑 Read the annual report for me")
                pdf = st.file_uploader("Upload the annual report (PDF)", type="pdf", key=f"ar_{sym}")
                rk = f"ar_res_{sym}"
                if pdf is not None and st.button("Extract audit & borrowing facts", disabled=not KEY):
                    with st.spinner("Reading the report (large PDFs take about a minute)…"):
                        text, n = ai.pdf_text(pdf)
                        res = ai.read_annual_report(text, KEY)
                    ss[rk] = {"res": res, "pages": n, "filled": CV.queue_ai_facts(sym, res)}
                    st.rerun()
                if rk in ss:
                    res, n_f = ss[rk]["res"], ss[rk]["filled"]
                    st.caption(f"Read {ss[rk]['pages']} pages; only audit, borrowing, related-party and contingent-liability passages were sent to the AI.")
                    if n_f:
                        st.success(f"Filled {n_f} figures into Forensic checks → 'Annual-report figures'. Check them against the PDF.")
                    st.json(res)
                    op = str(res.get("audit_opinion") or "").lower()
                    if any(w in op for w in ("qualified", "adverse", "disclaimer")) and "unmodified" not in op:
                        st.error("The audit opinion is modified. Tick it under Summary → 'Audit opinion and default'.")
            st.markdown("#### 💬 Ask about this borrower")
            ck = f"chat_{sym}_{md}"
            ss.setdefault(ck, [])
            for m in ss[ck]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
            if qn := st.chat_input("e.g. Why is the default probability higher than last year?", disabled=not KEY):
                ss[ck].append({"role": "user", "content": qn})
                try:
                    ans = ai.answer(qn, ctx, ss[ck], KEY)
                    chk = ai.check_numbers(ans, ctx)
                    if chk["unmatched"]:
                        ans += f"\n\n_⚠ Fact check: {', '.join(chk['unmatched'])} not found in the calculations._"
                except Exception as e:  # noqa: BLE001
                    ans = "The AI service didn't answer (it is often busy for a minute). Please ask again."
                ss[ck].append({"role": "assistant", "content": ans})
                st.rerun()


# =============================================================================== PAGE: model lab
def _stars(p):
    return "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))


def page_models():
    import panel as P
    st.title("Model lab: what drives a borrower's leverage?")
    st.markdown(f"<div class='sub'>Sessions 15-20 · the Session 20 question: <i>identify what drives a company's Debt-to-Equity ratio "
                f"so the bank can assess financing behaviour</i> · panel of every firm-year in the loan book</div>", unsafe_allow_html=True)
    syms = tuple(ss.book.dropna()["symbol"].tolist())
    with st.status(f"Loading statements for {len(syms)} borrowers…", expanded=False) as stt:
        comps = {}
        for s_ in syms:
            try:
                comps[s_] = c_fetch(s_)
            except Exception:  # noqa: BLE001
                pass
        stt.update(label=f"Loaded {len(comps)} of {len(syms)} borrowers", state="complete")
    if len(comps) < 3:
        st.warning(f"Only {len(comps)} of {len(syms)} borrowers could be loaded, and a panel needs at least 3. "
                   "Yahoo Finance may be limiting requests: try again in a minute.")
        if st.button("Try again"):
            st.rerun()
        return
    df = P.build_panel(comps)

    c1, c2 = st.columns([1, 3])
    tgt = c1.selectbox("What we explain (dependent variable)", list(P.TARGETS), format_func=P.TARGETS.get)
    xs = c2.multiselect("Possible drivers", list(P.DRIVERS), default=["roa", "tangibility", "size", "current_ratio", "icr_log"],
                        format_func=lambda k: P.DRIVERS[k][0])
    if not xs:
        st.info("Pick at least one driver.")
        return
    res = P.run(df, tgt, xs)
    if not res["ok"]:
        st.warning(res["reason"])
        return
    lab = {k: P.DRIVERS[k][0] for k in xs} | {"const": "Constant"}

    st.markdown(f"##### Step 1 · The panel: {res['n']} firm-years from {res['N']} borrowers, FY{res['years'][0]}-FY{res['years'][-1]}")
    st.caption("Each borrower is observed over several years, so the same firm appears more than once: that's what makes it panel data "
               "and why plain regression may mislead. Values are trimmed at the 5th/95th percentile so one odd year can't drive the result.")
    with st.expander("See the data and how each driver is built"):
        st.dataframe(pd.DataFrame([{"Driver": v[0], "Formula": v[1]} for k, v in P.DRIVERS.items() if k in xs]), hide_index=True, width="stretch")
        st.dataframe(res["data"].round(3), hide_index=True, width="stretch")

    st.markdown("##### Step 2 · Multicollinearity check (VIF)")
    vf = res["vif"]
    vrows = [{"Driver": lab[k], "VIF": f"{v:.2f}", "Reading": "🔴 severe (>10), drop one" if v > 10 else ("🟡 watch (5-10)" if v > 5 else "🟢 fine")}
             for k, v in vf.items()]
    cA, cB = st.columns([1.2, 1])
    cA.dataframe(pd.DataFrame(vrows), hide_index=True, width="stretch")
    cB.info("VIF asks whether two drivers are 'giving the same signal' (Session 15-16). Putting Debt/Equity and another leverage "
            "ratio in one model is the classic mistake. Above 10 is a problem.")

    st.markdown("##### Step 3 · Three ways to estimate it")
    rows = []
    for k in xs:
        row = {"Driver": lab[k]}
        for name, t in [("Pooled OLS", res["pooled"]), ("Fixed effects", res["fe"]), ("Random effects", res["re"])]:
            row[name] = f"{t.loc[k, 'coef']:+.3f}{_stars(t.loc[k, 'p'])}  (p={t.loc[k, 'p']:.2f})"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("*** p<1% · ** p<5% · * p<10%. Pooled OLS treats all firms as clones; Fixed effects lets each firm keep its own 'DNA' "
               "(SAIL vs JSW); Random effects treats firm differences as random draws. "
               f"Pooled R² {res['r2_pooled']:.2f} · within R² (FE) {res['r2_within']:.2f}.")

    st.markdown("##### Step 4 · Which model should we trust? (Sessions 17-19)")
    F, pF, d1, d2 = res["tests"]["F"]
    LM, pLM = res["tests"]["LM"]
    H, pH, k_ = res["tests"]["Hausman"]
    trows = [
        ["F-test", "Does each company have its own personality?", "Pooled OLS vs Fixed effects", f"F({d1},{d2}) = {F:.2f}", f"{pF:.3f}",
         "Firms differ → FE beats pooled" if pF < 0.05 else "No firm effects → pooled is fine"],
        ["Breusch-Pagan LM", "Is there a hidden backstory behind each firm?", "Pooled OLS vs Random effects", f"χ²(1) = {LM:.2f}", f"{pLM:.3f}",
         "Panel structure exists → RE beats pooled" if pLM < 0.05 else "No random effects → pooled is fine"],
        ["Hausman", "Are firm differences correlated with the drivers?", "Fixed vs Random effects", f"χ²({k_}) = {H:.2f}", f"{pH:.3f}",
         "Correlated → RE is biased, use FE" if pH < 0.05 else "Not correlated → RE is consistent and more efficient"],
    ]
    st.dataframe(pd.DataFrame(trows, columns=["Test", "Question (from the slides)", "Compares", "Statistic", "p-value", "Decision at 5%"]),
                 hide_index=True, width="stretch")

    fin = res["final"]
    ch = res["chosen"]
    sig = [(k, ch.loc[k, "coef"]) for k in xs if ch.loc[k, "p"] < 0.10]
    if sig:
        parts = [f"higher **{lab[k].lower()}** goes with {'more' if c_ > 0 else 'less'} debt" for k, c_ in sig]
        story = "; ".join(parts)
    else:
        story = "none of the chosen drivers is statistically significant, so leverage here is mostly firm-specific"
    st.success(f"**Final model: {fin}.** In this loan book, {story}.")

    st.markdown("##### Step 5 · Use it: who borrows more than their fundamentals justify?")
    pooled = res["re"] if fin == "Random Effects" else res["pooled"]
    dd = res["data"]
    last = dd.sort_values("year").groupby("firm").tail(1).copy()
    last["Predicted"] = pooled.loc["const", "coef"] + sum(pooled.loc[k, "coef"] * last[k] for k in xs)
    last["Predicted"] = last["Predicted"].clip(lower=0)
    last["Actual"] = last[tgt]
    last["Gap"] = last["Actual"] - last["Predicted"]
    last = last.sort_values("Gap", ascending=False)
    fmt_k = "pct" if tgt == "debt_assets" else "x"
    show = pd.DataFrame({"Borrower": last["firm"], "Year": "FY" + last["year"].astype(str),
                         "Actual": [fmt(v, fmt_k) for v in last["Actual"]], "Justified by fundamentals": [fmt(v, fmt_k) for v in last["Predicted"]],
                         "Gap": [("🔴 " if g > 0.1 else ("🟢 " if g < -0.1 else "⚪ ")) + (f"{g * 100:+.0f} pts" if tgt == "debt_assets" else f"{g:+.2f}x")
                                 for g in last["Gap"]]})
    st.dataframe(show, hide_index=True, width="stretch", height=36 * (len(show) + 1) + 4)
    st.caption(f"'Justified' uses the {'random-effects' if fin == 'Random Effects' else 'pooled'} model (fixed effects can't predict a 'typical' firm), i.e. what a typical borrower with these ratios would carry. A large positive gap means the "
               "borrower carries more debt than its profitability, assets and coverage support: a candidate for tighter limits.")


# =============================================================================== PAGE: settings
def page_settings():
    st.markdown("# Loan book & settings")
    st.markdown("<div class='sub'>Change who we lend to, our risk limits and the stress tests. Each tab shows the effect as you change it.</div>",
                unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["🏦 Loan book", "🎯 Risk limits", "🌪 Stress test"], key="stab", bind="query-params")
    with t1:
        st.markdown("Upload a CSV with columns **symbol, exposure_cr, tenor_years** (e.g. `TATASTEEL.NS, 900, 5`), or edit the table. "
                    "NSE symbols end in `.NS`, BSE in `.BO`.")
        up = st.file_uploader("Loan book file", type="csv")
        if up is not None and ss.get("_last_upload") != up.file_id:
            try:
                u = pd.read_csv(up)
                u.columns = [c.strip().lower() for c in u.columns]
                missing = [c for c in ("symbol", "exposure_cr") if c not in u.columns]
                if missing:
                    raise ValueError("missing column " + ", ".join(missing))
                ss.book_prev = ss.book.copy()
                ss.book = pd.DataFrame({"symbol": u["symbol"].astype(str).str.upper().str.strip(),
                                        "exposure_cr": pd.to_numeric(u["exposure_cr"], errors="coerce"),
                                        "tenor_years": (pd.to_numeric(u["tenor_years"], errors="coerce") if "tenor_years" in u
                                                        else pd.Series([3.0] * len(u)))})
                ss["_last_upload"] = up.file_id
                ss["_book_msg"] = f"Loaded {len(ss.book)} borrowers from {up.name}."
            except Exception as e:  # noqa: BLE001
                why = str(e) if "missing column" in str(e) else "it doesn't look like a CSV with those columns"
                st.error(f"Couldn't use {up.name}: {why}. Your current book is unchanged.")
        edited = st.data_editor(ss.book, num_rows="dynamic", hide_index=True, width="stretch",
                                height=min(36 * (len(ss.book) + 2) + 4, 640),
                                column_config={"symbol": st.column_config.TextColumn("NSE/BSE symbol", required=True),
                                               "exposure_cr": st.column_config.NumberColumn("Loan (₹ cr)", min_value=0.0, required=True),
                                               "tenor_years": st.column_config.NumberColumn("Years left", min_value=0.5)})
        ss.book = edited
        # field-level checks next to the table (cell.invalid), not on another page
        sy = ss.book["symbol"].fillna("").astype(str).str.strip()
        bad = [x for x in sy if x and not re.fullmatch(r"[A-Z0-9&\-]+\.(NS|BO)", x.upper())]
        if bad:
            st.warning("These don't look like NSE/BSE symbols: " + ", ".join(f"**{x}**" for x in bad)
                       + ". Add `.NS` (NSE) or `.BO` (BSE), e.g. `TATASTEEL.NS`.")
        lf = {k: v for k, v in ss.get("last_failed", {}).items() if k in set(sy)}
        if lf:
            st.warning("Last time these couldn't be loaded: " + "; ".join(f"**{k}**: {v}" for k, v in lf.items()) + ".")
        if ss.get("_book_msg"):
            m1, m2 = st.columns([5, 1])
            m1.success(ss["_book_msg"])
            if "book_prev" in ss and m2.button("Undo", use_container_width=True):
                ss.book, ss.book_prev = ss.book_prev, ss.book
                ss["_book_msg"] = "Previous book restored."
                st.rerun()
        b1, b2 = st.columns(2)
        b1.download_button("Download as CSV", ss.book.to_csv(index=False), "loan_book.csv", use_container_width=True)
        if b2.button("Restore the starter book", use_container_width=True, help="Replaces the table with the 15-borrower example. You can undo."):
            ss.book_prev = ss.book.copy()
            ss.book = pd.DataFrame(C.SAMPLE_BOOK, columns=["symbol", "exposure_cr", "tenor_years"])
            ss["_book_msg"] = "Starter book restored."
            st.rerun()
        st.caption("Loan amounts in the starter book are illustrative, not real loans.")

    def slider(label, key, lo, hi, step=1, help_=None, fmt_=None):
        val = st.slider(label, lo, hi, ss[key], step, key=f"w_{key}", help=help_, format=fmt_)
        ss[key] = val

    with t2:
        st.markdown("The bank's **risk appetite**: caps it promises not to cross.")
        slider("Largest single borrower, max % of book", "lim_single", 5, 30, help_="RBI concentration norms cap single-borrower exposure.")
        slider("Largest sector, max % of book", "lim_sector", 10, 50)
        slider("Loans on watch or impaired, max % of book", "lim_stage", 5, 50)
        slider("Expected loss, max % of book", "lim_ecl", 0.5, 10.0, 0.5, fmt_="%.1f%%")
        if t2.open:
            preview_limits()
    with t3:
        st.markdown("Expected loss is a weighted average of three futures. Set how bad each one is and how likely.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Adverse** (a bad year)")
            slider("Profit (EBITDA) change %", "a_e", -50, 0)
            slider("Interest rate rise (basis points)", "a_r", 0, 500, 50)
            slider("Chance of this happening %", "w_a", 0, 60)
        with c2:
            st.markdown("**Severe** (a crisis)")
            slider("Profit (EBITDA) change % ", "s_e", -80, 0)
            slider("Interest rate rise (basis points) ", "s_r", 0, 600, 50)
            slider("Customers pay late: receivables recovered less by %", "s_h", 0, 60)
            slider("Chance of this happening % ", "w_s", 0, 40)
        st.info(f"Base case gets the remaining weight: **{max(0, 100 - ss.w_a - ss.w_s)}%**.")
        if t3.open:
            preview_stress()


def _scored():
    df, failed, asof = c_book(book_tuple(), mode(), scen_key())
    return df, asof


def preview_limits():
    with st.container(border=True):
        st.markdown("**Effect right now** (also on Overview)")
        with st.spinner("Re-checking the book…"):
            df, asof = _scored()
        if df.empty:
            st.caption("No borrower scored yet.")
            return
        for x in limit_check(summary(df), limits()):
            lab = "🔴 Breached" if x["breach"] else ("🟡 Close to limit" if x["utilisation"] > 0.8 else "🟢 OK")
            st.markdown(f"{lab} · {x['limit']}: {x['actual']:.1%} of {x['cap']:.1%} cap")
        st.caption(f"Data as of {asof}.")


def preview_stress():
    with st.container(border=True):
        st.markdown("**Effect right now** (also on Overview)")
        with st.spinner("Re-running the stress test on every borrower…"):
            df, asof = _scored()
        if df.empty:
            st.caption("No borrower scored yet.")
            return
        sm_ = summary(df)
        p1, p2 = st.columns(2)
        p1.metric("Expected loss (weighted)", f"₹{sm_['ecl_cr']:,.0f} cr", f"{sm_['ecl_pct']:.1%} of book", delta_color="off", delta_arrow="off", border=True)
        p2.metric("Severe-case loss", f"₹{sm_['ecl_severe_cr']:,.0f} cr", delta_color="off", border=True)
        st.caption(f"Data as of {asof}.")


# =============================================================================== PAGE: method
def page_method():
    st.markdown("# How RiskLens works")
    st.markdown("<div class='sub'>Every number traces back to the FSAFA course. Extensions beyond the syllabus are clearly labelled and switchable.</div>",
                unsafe_allow_html=True)
    st.markdown("""
#### The chain, in one line
**Ratios** (liquidity, solvency, DuPont, earnings quality, growth) → **forensic checks** (Beneish, Montier, Piotroski, Benford, Sloan, REM,
professor's signals) → **bankruptcy models** (Altman, Ohlson, Zmijewski, Springate, Fulmer, KZ) → **default probability** ×
**integrity multiplier** → × **loss if default** (realisable values) × **amount lent** = **expected loss** → status → action.
""")
    st.markdown("#### Where each class session shows up")
    cov = [
        ["1-2", "Role table (numbers that matter), DuPont & modified DuPont, core vs one-off profit, red-flag table, EPS growth",
         "Borrower → Summary (role cards), Ratios (DuPont), Red flags"],
        ["3-4", "Current, quick, cash ratios, DIR, working-capital days, CCE (CFO/EBITDA), FCF, burn rate & runway, debt & equity ratios",
         "Borrower → Ratios (Liquidity, Solvency)"],
        ["5-6", "7-step liquidity diagnostic, TACR (realisable weights), DSCR, LLCR, interest coverage, debt sizing",
         "Borrower → Ratios (7-step table), Covenants, Loss if default"],
        ["7-8", "Sloan, balance-sheet & cash-flow accruals, Beneish M, Montier C, Piotroski F, Altman Z/Z'/Z'', fraud triangle, "
                "advance-to-revenue, purchase-to-inventory (Coffee Day)", "Borrower → Forensic checks, Default models"],
        ["9-10", "Ohlson O (probability), FFO/TL, Benford's law, forensic scores for analysts",
         "Borrower → Default models, Forensic checks; base default probability"],
        ["11-12", "Zmijewski, Springate, Fulmer, KZ; IGR & SGR; market ratios (P/E, PEG, PEGY); Behavioural Velocity, Peer Group "
                  "Anomaly Index, Liquidity-to-Profitability, Collateral Propensity Score; real earnings management",
         "Default models, Ratios (Growth, Market), Forensic checks, Peers"],
        ["15-16", "P/OCF; multicollinearity & VIF; regression discontinuity / difference-in-differences (policy effects)",
         "Ratios (Market), Model lab (VIF)"],
        ["17-19", "Pooled OLS, fixed effects, random effects; F-test, Breusch-Pagan LM, Hausman", "Model lab"],
        ["20", "Model development: what drives a firm's Debt-to-Equity", "Model lab (leverage drivers, over-borrowers)"],
    ]
    st.markdown("| Session | What was taught | Where in RiskLens |\n|---|---|---|\n" +
                "\n".join(f"| {a_} | {b_} | {c_} |" for a_, b_, c_ in cov))
    st.caption("RDD and difference-in-differences need a policy event and a control group, so they are discussed in the report rather than "
               "run on a single loan book.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### What each status means")
        st.markdown("🟢 **Performing**: no significant rise in credit risk.  \n🟡 **Watch**: default probability above 10%, doubled in a year, "
                    "3+ bankruptcy models in danger, serious forensic combination, negative net worth or 2 years of earnings below interest.  \n"
                    "🔴 **Impaired**: negative net worth *and* earnings below interest, or a reported default.")
        st.markdown("#### The integrity multiplier (new metric)")
        st.dataframe(pd.DataFrame([{"Forensic evidence": v[1], "Adds": f"+{v[0]}"} for v in C.INTEGRITY_UPLIFTS.values()]),
                     hide_index=True, width="stretch")
        st.caption("Benford's law is shown but does not change the score: reported line items aren't transaction data (Session 9-10).")
    with c2:
        st.markdown("#### Syllabus only vs extensions")
        st.dataframe(pd.DataFrame([
            ["Default probability", "Average of Ohlson & Zmijewski", "Altman EM-score rating blended with Merton market model → Indian default rates"],
            ["Status", "Risk class 1/2/3", "RBI Expected Credit Loss Stage 1/2/3 with lifetime loss for Stage 2/3"],
            ["Concentration", "Limit utilisation", "+ HHI index"],
            ["AI", "Committee note, briefing, report reader, chat", "+ news sentiment scan"],
        ], columns=["Item", "Syllabus only", "With extensions"]), hide_index=True, width="stretch")
        st.markdown("#### Key assumptions")
        st.markdown(f"Risk-free rate {C.RISK_FREE_RATE:.2%} · equity risk premium {C.EQUITY_RISK_PREMIUM:.2%} · realisable values: cash 100%, "
                    "debtors 80%, stock 40%, plant 50% · loss if default bounded 10-90% · Indian 1-yr default rates (extension): "
                    + ", ".join(f"{k} {v:.1%}" for k, v in DEFAULT_RATE.items() if k != "D")
                    + " · distance-to-default bands: " + ", ".join(f"≥{lo:g} {r}" for lo, r in DD_BANDS[:-1]))
    st.markdown("#### Glossary")
    st.dataframe(pd.DataFrame(list(GLOSS.items()), columns=["Term", "Meaning"]), hide_index=True, width="stretch")


# =============================================================================== navigation
PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon="📊", default=True),
    "borrower": st.Page(page_borrower, title="Borrower", icon="🔍", url_path="borrower"),
    "settings": st.Page(page_settings, title="Loan book & settings", icon="⚙️", url_path="settings"),
    "models": st.Page(page_models, title="Model lab", icon="🧮", url_path="models"),
    "method": st.Page(page_method, title="How it works", icon="📘", url_path="method"),
}
st.navigation(list(PAGES.values()), position="top").run()

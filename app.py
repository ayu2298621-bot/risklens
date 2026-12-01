"""RiskLens - integrity-adjusted credit-loss monitor for a bank's risk manager.
FSAFA 'Working with AI' project.  Run:  streamlit run app.py"""
from __future__ import annotations

import copy
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai
import report
import config as C
from calibration import DEFAULT_RATE, DD_BANDS
from data import fetch, search
from peers import PEER_RATIOS, anomaly, find_peers, peer_table
from portfolio import limit_check, run_book, summary
from ratios import FAMILIES, REG, light, ok
from risk import assess

st.set_page_config(page_title="RiskLens · Credit-loss monitor", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ style ---
GOOD, WARN, SERIOUS, CRIT, BLUE, ORANGE, GREY = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d", "#257de0", "#f47230", "#b8b8b8"
LIGHT = {"green": GOOD, "amber": WARN, "red": CRIT, "grey": "#cccccc"}
STAGE_COL = {1: GOOD, 2: WARN, 3: CRIT}
st.markdown("""<style>
.block-container{padding-top:3rem;padding-bottom:2rem}
.card{border:1px solid #e6e6e6;border-radius:10px;padding:12px 14px;background:#fff;height:100%}
.k{font-size:.72rem;color:#666;text-transform:uppercase;letter-spacing:.04em}
.v{font-size:1.55rem;font-weight:700;color:#191919;line-height:1.2}
.s{font-size:.8rem;color:#666}
.tag{display:inline-block;font-size:.66rem;font-weight:600;padding:1px 6px;border-radius:4px;margin-left:6px;vertical-align:middle}
.syl{background:#e8f1fc;color:#1757ac;border:1px solid #b6d5f8}
.ext{background:#f1edfd;color:#5236b8;border:1px solid #cfc4f7}
.flag{border-left:4px solid;padding:6px 10px;margin-bottom:7px;background:#fafafa;border-radius:4px}
.badge{display:inline-block;font-weight:700;padding:2px 10px;border-radius:6px;color:#191919}
</style>""", unsafe_allow_html=True)


def tag(kind="syl", text=None):
    t = text or ("SYLLABUS" if kind == "syl" else "EXTENSION · beyond syllabus")
    return f"<span class='tag {kind}'>{t}</span>"


def fmt(v, k="num"):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    return {"pct": f"{v * 100:.1f}%", "x": f"{v:.2f}x", "days": f"{v:.0f} d", "months": f"{v:.1f} mo",
            "cr": f"₹{v:,.1f} cr", "int": f"{v:.0f}", "pd": f"{v * 100:.2f}%"}.get(k, f"{v:.2f}")


def card(label, value, sub="", t=""):
    return f"<div class='card'><div class='k'>{label}{t}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>"


STAGE_NAME = {"extended": {1: "Stage 1 · Performing", 2: "Stage 2 · Significant increase in credit risk", 3: "Stage 3 · Credit-impaired"},
              "syllabus": {1: "Risk class 1 · Performing", 2: "Risk class 2 · Watch", 3: "Risk class 3 · Impaired"}}


# ------------------------------------------------------------------ cache ---
@st.cache_data(ttl=1800, show_spinner=False)
def c_fetch(sym):
    return fetch(sym)


@st.cache_data(ttl=3600, show_spinner=False)
def c_search(q):
    return search(q) if q and len(q) >= 2 else []


@st.cache_data(ttl=1800, show_spinner=False)
def c_book(book: tuple, mode: str, scen_key: tuple):
    scen = {k: dict(zip(["weight", "ebitda_shock", "rate_shock", "collection_haircut"], v)) for k, v in scen_key}
    df, failed = run_book(list(book), workers=3, mode=mode, scenarios=scen, fetcher=c_fetch)
    return df.drop(columns=["_company"], errors="ignore"), failed


@st.cache_data(ttl=3600, show_spinner=False)
def c_peers(sym, industry, mcap):
    return find_peers(sym, industry, mcap)


@st.cache_data(ttl=1800, show_spinner=False)
def c_peer_table(symbols: tuple, mode: str):
    return peer_table(list(symbols), mode)


# ------------------------------------------------------------------ sidebar ---
with st.sidebar:
    st.markdown("### 🛡️ RiskLens")
    st.caption("Integrity-adjusted credit-loss monitor for a bank's **risk manager**: *How much can we lose?*")
    ext = st.toggle("Include beyond-syllabus extensions", value=False,
                    help="OFF: only FSAFA course models (ratios, forensic & distress models; loss = default rate × loss "
                         "rate × exposure). ON: adds calibrated PD & implied rating, Merton distance-to-default, "
                         "RBI-style ECL staging with lifetime PD, HHI concentration and AI news scan.")
    mode = "extended" if ext else "syllabus"
    st.markdown(tag("ext", "Extensions ON") if ext else tag("syl", "Syllabus only"), unsafe_allow_html=True)
    view = st.radio("View", ["📊 Portfolio", "🔍 Borrower deep dive"], label_visibility="collapsed")

    st.markdown("**Loan book**")
    up = st.file_uploader("Upload CSV: symbol, exposure_cr, tenor_years", type="csv")
    if up is not None:
        try:
            u = pd.read_csv(up)
            u.columns = [c.strip().lower() for c in u.columns]
            st.session_state["book"] = pd.DataFrame({"symbol": u["symbol"].str.upper().str.strip(),
                                                     "exposure_cr": u["exposure_cr"].astype(float),
                                                     "tenor_years": u.get("tenor_years", pd.Series([3] * len(u))).astype(float)})
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read CSV: {e}")
    if "book" not in st.session_state:
        st.session_state["book"] = pd.DataFrame(C.SAMPLE_BOOK, columns=["symbol", "exposure_cr", "tenor_years"])
    with st.expander("Edit loan book", expanded=False):
        st.session_state["book"] = st.data_editor(st.session_state["book"], num_rows="dynamic", hide_index=True, key="book_ed")
        st.download_button("Download book template (CSV)", st.session_state["book"].to_csv(index=False), "loan_book.csv")
    st.caption("Sample exposures are illustrative, not real loans.")

    with st.expander("Risk-appetite limits"):
        lim = {"single": st.slider("Single borrower, max % of book", 5, 30, 15) / 100,
               "sector": st.slider("Single sector, max % of book", 10, 50, 30) / 100,
               "stage23": st.slider("Stage 2+3 share, max %", 5, 50, 25) / 100,
               "ecl": st.slider("Expected loss / book, max %", 0.5, 10.0, 3.0, 0.5) / 100}

    with st.expander("Stress scenarios (portfolio sliders)"):
        st.caption("Probability-weighted expected loss across scenarios.")
        a_e = st.slider("Adverse: EBITDA change %", -50, 0, -20)
        a_r = st.slider("Adverse: interest rate +bp", 0, 500, 200, 50)
        s_e = st.slider("Severe: EBITDA change %", -80, 0, -40)
        s_r = st.slider("Severe: interest rate +bp", 0, 600, 300, 50)
        s_h = st.slider("Severe: receivable collection haircut %", 0, 60, 20)
        w_a = st.slider("Weight: adverse %", 0, 60, 30)
        w_s = st.slider("Weight: severe %", 0, 40, 10)
    w_b = max(0, 100 - w_a - w_s)
    scen_key = (("Base", (w_b / 100, 0.0, 0.0, 0.0)), ("Adverse", (w_a / 100, a_e / 100, a_r / 10000, 0.0)),
                ("Severe", (w_s / 100, s_e / 100, s_r / 10000, s_h / 100)))
    SCEN = {k: dict(zip(["weight", "ebitda_shock", "rate_shock", "collection_haircut"], v)) for k, v in scen_key}
    st.caption("Data: Yahoo Finance (live prices; annual statements). Signals for investigation, not proof of wrongdoing.")

book = st.session_state["book"].dropna()
book_t = tuple((r.symbol, float(r.exposure_cr), float(r.tenor_years)) for r in book.itertuples())
key = ai.get_key()


def notes_store():
    return st.session_state.setdefault("watch", {})


# ======================================================================= PORTFOLIO
if view.startswith("📊"):
    st.markdown(f"<div class='k'>Risk Management Committee view · {len(book)} borrowers {tag('syl') if not ext else tag('ext', 'Syllabus + extensions')}</div>",
                unsafe_allow_html=True)
    st.markdown("## How much can we lose on this loan book?")
    with st.spinner("Scoring every borrower on live data (first run ~20 s)…"):
        df, failed = c_book(book_t, mode, scen_key)
    if failed:
        st.warning("Not scored: " + ", ".join(f"{k} ({v})" for k, v in failed.items()))
    if df.empty:
        st.stop()
    sm = summary(df)
    lc = limit_check(sm, lim)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(card("Exposure", f"₹{sm['ead_cr']:,.0f} cr", f"{len(df)} borrowers"), unsafe_allow_html=True)
    k2.markdown(card("Expected loss", f"₹{sm['ecl_cr']:,.0f} cr", f"{sm['ecl_pct']:.2%} of book · probability-weighted",
                     tag("syl", "S1-2: default × loss rate")), unsafe_allow_html=True)
    k3.markdown(card("Severe-scenario loss", f"₹{sm['ecl_severe_cr']:,.0f} cr",
                     f"{sm['ecl_severe_cr'] / sm['ecl_cr'] - 1:+.0%} vs weighted" if sm["ecl_cr"] else ""), unsafe_allow_html=True)
    k4.markdown(card("Stage 2 + 3" if ext else "Risk class 2 + 3", f"{sm['stage23_share']:.0%}",
                     " · ".join(f"{STAGE_NAME[mode][k].split(' · ')[0]}: {v}" for k, v in sorted(sm["stage_count"].items()))),
                unsafe_allow_html=True)
    n_breach = sum(x["breach"] for x in lc)
    k5.markdown(card("Limit breaches", f"{n_breach} of {len(lc)}", "risk-appetite framework"), unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("#### Where does the loss sit?")
        top = df.sort_values("ecl_cr", ascending=True).tail(10)
        fig = go.Figure(go.Bar(x=top["ecl_cr"], y=top["name"].str.slice(0, 32), orientation="h",
                               marker_color=[STAGE_COL[s] for s in top["stage"]], text=[f"₹{v:,.0f} cr" for v in top["ecl_cr"]],
                               textposition="outside", hovertemplate="%{y}: ₹%{x:,.1f} cr<extra></extra>"))
        fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=50, t=10, b=10), xaxis_title="Expected loss (₹ cr)",
                          xaxis=dict(range=[0, float(top["ecl_cr"].max()) * 1.3]))
        st.plotly_chart(fig, width="stretch")
        st.caption("Bar colour = stage (green 1 · amber 2 · red 3).")
    with c2:
        st.markdown("#### Risk-appetite limits")
        for x in lc:
            col = CRIT if x["breach"] else (WARN if x["utilisation"] > 0.8 else GOOD)
            pct = min(x["utilisation"], 1.5) / 1.5 * 100
            st.markdown(f"<div class='s'><b>{x['limit']}</b> {('· ' + x['driver']) if x['driver'] else ''} — "
                        f"{x['actual']:.1%} vs cap {x['cap']:.1%} {'⚠ BREACH' if x['breach'] else ''}</div>"
                        f"<div style='height:8px;background:#efefef;border-radius:4px;margin:3px 0 10px'>"
                        f"<div style='width:{pct:.0f}%;height:8px;border-radius:4px;background:{col}'></div></div>",
                        unsafe_allow_html=True)
        if ext:
            st.markdown(f"**Concentration (HHI)** {tag('ext')}<br><span class='s'>Borrower {sm['hhi_borrower']:,.0f} · "
                        f"Sector {sm['hhi_sector']:,.0f} (above 2,500 = highly concentrated)</span>", unsafe_allow_html=True)
        sec = pd.Series(sm["sector_share"])
        fig = go.Figure(go.Bar(x=sec.values * 100, y=sec.index, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.1f}% of book<extra></extra>"))
        fig.add_vline(x=lim["sector"] * 100, line=dict(color=CRIT, dash="dot"))
        fig.update_layout(template="plotly_white", height=230, margin=dict(l=10, r=10, t=25, b=10),
                          title=dict(text="Exposure by sector (% of book; dotted = cap)", font=dict(size=13)))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Borrower register")
    reg = df.sort_values("ecl_cr", ascending=False).copy()
    w = notes_store()
    reg["watch"] = reg["symbol"].map(lambda s: s in w)
    reg["note"] = reg["symbol"].map(lambda s: w.get(s, ""))
    reg["migration"] = [("▼ worse" if (ok(p) and s > p) else ("▲ better" if ok(p) and s < p else "→")) for s, p in zip(reg["stage"], reg["prev_stage"])]
    show = pd.DataFrame({
        "Watch": reg["watch"], "Borrower": reg["name"], "Sector": reg["sector"], "Exposure ₹cr": reg["ead_cr"],
        "Stage" if ext else "Risk class": reg["stage"], "vs last yr": reg["migration"],
        **({"Implied rating": reg["implied_rating"]} if ext else {}),
        "IA-PD": reg["ia_pd"] * 100, "Integrity ×": reg["multiplier"], "LGD": reg["lgd"] * 100,
        "Exp. loss ₹cr": reg["ecl_cr"], "Severe ₹cr": reg["ecl_severe_cr"], "High flags": reg["flags_high"],
        "Action": reg["action"], "Note": reg["note"], "symbol": reg["symbol"]})
    ed = st.data_editor(show, hide_index=True, width="stretch", disabled=[c for c in show.columns if c not in ("Watch", "Note")],
                        column_config={"IA-PD": st.column_config.NumberColumn(format="%.2f%%"),
                                       "LGD": st.column_config.NumberColumn(format="%.0f%%"),
                                       "Exp. loss ₹cr": st.column_config.NumberColumn(format="%.1f"),
                                       "Severe ₹cr": st.column_config.NumberColumn(format="%.1f"),
                                       "Integrity ×": st.column_config.NumberColumn(format="%.1f"),
                                       "symbol": None, "Watch": st.column_config.CheckboxColumn(help="Add to watch-list"),
                                       "Note": st.column_config.TextColumn(help="Review note (kept for this session)")}, key="reg")
    st.session_state["watch"] = {r["symbol"]: (r["Note"] or "") for _, r in ed.iterrows() if r["Watch"]}
    st.caption("IA-PD = integrity-adjusted probability of default (base PD × integrity multiplier). "
               "Tick 'Watch' and add notes; export below.")

    m1, m2 = st.columns(2)
    with m1:
        if sm["migration"] is not None:
            st.markdown(f"**{'Stage' if ext else 'Risk-class'} migration (last FY → this FY)**")
            mg = sm["migration"].copy()
            mg.index = [f"from {i}" if i else "new" for i in mg.index]
            mg.columns = [f"to {c}" for c in mg.columns]
            st.dataframe(mg, width="stretch")
        if sm["downgrades"]:
            st.error("Moved to a worse stage this year: " + ", ".join(sm["downgrades"]))
    with m2:
        st.markdown(f"**AI portfolio briefing** {tag('syl', 'AI')}", unsafe_allow_html=True)
        pctx = {"mode": mode, "book_exposure_cr": round(sm["ead_cr"], 1), "expected_loss_cr": round(sm["ecl_cr"], 1),
                "expected_loss_pct_of_book": round(sm["ecl_pct"], 4), "severe_loss_cr": round(sm["ecl_severe_cr"], 1),
                "stage_counts": {str(k): int(v) for k, v in sm["stage_count"].items()},
                "stage23_share": round(sm["stage23_share"], 4), "downgrades": sm["downgrades"],
                "limits": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in lc],
                "sector_share": {k: round(v, 4) for k, v in sm["sector_share"].items()},
                "borrowers": [{"name": r["name"], "stage": int(r["stage"]), "ia_pd": round(r["ia_pd"], 4), "lgd": round(r["lgd"], 3),
                               "expected_loss_cr": round(r["ecl_cr"], 1), "severe_loss_cr": round(r["ecl_severe_cr"], 1),
                               "action": r["action"], "high_flags": int(r["flags_high"])} for _, r in reg.iterrows()]}
        if st.button("Generate portfolio briefing", type="primary"):
            if key:
                try:
                    with st.spinner("Gemini is reading the book…"):
                        st.session_state["pbrief"] = ai.portfolio_note(pctx, key)
                except Exception as e:  # noqa: BLE001
                    st.error(f"AI unavailable: {e}")
            else:
                st.info("No Gemini key configured; add GEMINI_API_KEY to Streamlit secrets.")
        if st.session_state.get("pbrief"):
            st.markdown(st.session_state["pbrief"])
            chk = ai.check_numbers(st.session_state["pbrief"], pctx)
            (st.warning if chk["unmatched"] else st.success)(
                f"Number check: {chk['matched']}/{chk['checked']} numbers match the engine"
                + (f"; not found: {', '.join(chk['unmatched'])}" if chk["unmatched"] else "."))

    st.markdown("#### Export risk-committee pack")
    watch_df = pd.DataFrame([{"symbol": s, "name": df.set_index("symbol").loc[s, "name"] if s in set(df["symbol"]) else s, "note": n}
                             for s, n in st.session_state["watch"].items()])
    assumptions = {"Mode": mode, "Scenario weights": f"{w_b}/{w_a}/{w_s}", "Adverse": f"EBITDA {a_e}%, +{a_r}bp",
                   "Severe": f"EBITDA {s_e}%, +{s_r}bp, collections -{s_h}%", "Realisable weights": "Cash 100% / Debtors 80% / Stock 40% / PPE 50%",
                   "Integrity uplifts": "; ".join(f"{k} +{v[0]}" for k, v in C.INTEGRITY_UPLIFTS.items())}
    e1, e2, e3 = st.columns(3)
    e1.download_button("⬇ Excel pack", report.excel_pack(df, sm, lc, watch_df, assumptions), "RiskLens_pack.xlsx")
    e2.download_button("⬇ PDF pack", report.pdf_pack(sm, df, lc, watch_df, st.session_state.get("pbrief"), mode), "RiskLens_pack.pdf")
    e3.download_button("⬇ Watch-list (CSV)", watch_df.to_csv(index=False), "watchlist.csv", disabled=watch_df.empty)
    st.stop()

# ======================================================================= BORROWER
st.markdown(f"<div class='k'>Borrower deep dive {tag('syl') if not ext else tag('ext', 'Syllabus + extensions')}</div>", unsafe_allow_html=True)
cA, cB, cC, cD = st.columns([2.2, 2.2, 1, 1])
in_book = {f"{r.symbol} (in book)": r.symbol for r in book.itertuples()}
q = cA.text_input("Search any NSE/BSE company", "")
opts = dict(in_book)
for h in c_search(q):
    opts[f"{h['name']} · {h['symbol']}"] = h["symbol"]
choice = cB.selectbox("Borrower", list(opts.keys()), index=len(in_book) if q and len(opts) > len(in_book) else 0)
sym = opts[choice]
row_b = book[book.symbol == sym]
ead_in = cC.number_input("Exposure ₹cr", 1.0, 100000.0, float(row_b.exposure_cr.iloc[0]) if len(row_b) else 250.0, 50.0)
ten_in = cD.number_input("Tenor (yrs)", 1.0, 20.0, float(row_b.tenor_years.iloc[0]) if len(row_b) else 3.0, 1.0)

with st.expander("Governance inputs (annual report / news) — tick what applies"):
    g1, g2 = st.columns(2)
    gov = {"audit_issue": g1.checkbox("Qualified/adverse opinion or auditor resignation"),
           "defaulted": g2.checkbox("Reported default / 'D' rating")}

try:
    with st.spinner(f"Fetching {sym}…"):
        comp = c_fetch(sym)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load {sym}: {e}")
    st.stop()
a = assess(comp, ead_in, ten_in, gov, mode=mode, scenarios=SCEN)
if not a["applicable"]:
    st.info(a["reason"])
    st.stop()
b, r = a["scenarios"]["Base"], a["ratios"]
cal = b["pd_info"].get("calibration")

st.markdown(f"<div class='k'>{comp.sector or ''} · {comp.industry or ''} · {sym} · FY{a['year']} statements · live price "
            f"₹{comp.market.get('price', float('nan')):,.1f} ({comp.market.get('as_of', '')})</div>", unsafe_allow_html=True)
st.markdown(f"## {comp.name}")
sc = STAGE_COL[a["stage"]]
h1, h2, h3, h4, h5 = st.columns([1.6, 1, 1, 1, 1])
h1.markdown(f"<div class='card'><div class='k'>Decision</div><div class='badge' style='background:{sc}33;border:1px solid {sc}'>"
            f"{STAGE_NAME[mode][a['stage']]}</div><div style='margin-top:8px;font-weight:600'>{a['action']}</div>"
            f"<div class='s'>{' · '.join(a['stage_reasons'][:3])}</div></div>", unsafe_allow_html=True)
pd_label = "Calibrated PD" if ext else "Base PD (Ohlson + Zmijewski)"
h2.markdown(card(pd_label, fmt(b["base_pd"], "pd"),
                 (f"Implied rating {cal['implied_rating']}" if cal else "S9-12 models, 12-month"),
                 tag("ext") if ext else tag("syl", "S9-12")), unsafe_allow_html=True)
h3.markdown(card("Integrity-adjusted PD", fmt(b["ia_pd"], "pd"), f"× {a['integrity']['multiplier']:.1f} integrity multiplier",
                 tag("syl", "NEW METRIC")), unsafe_allow_html=True)
h4.markdown(card("Loss given default", fmt(b["lgd"], "pct"), f"asset cover {fmt(b['asset_cover'], 'x')}", tag("syl", "S5-6 TACR weights")),
            unsafe_allow_html=True)
h5.markdown(card("Expected loss", f"₹{a['ecl'] / 1e7:,.1f} cr", f"{a['ecl_pct']:.2%} of ₹{ead_in:,.0f} cr · "
                 f"severe ₹{a['scenarios']['Severe']['ecl'] / 1e7:,.1f} cr"), unsafe_allow_html=True)

fl, fr = st.columns([1.4, 1])
with fl:
    st.markdown("#### Red flags")
    if not a["flags"]:
        st.success("No red flags triggered.")
    for f in a["flags"]:
        c_ = {"High": CRIT, "Medium": SERIOUS, "Low": WARN}[f["severity"]]
        st.markdown(f"<div class='flag' style='border-color:{c_}'><b>{f['severity']}</b> · <b>{f['title']}</b><br>"
                    f"<span class='s'>{f['detail']}</span><br><span class='s'>📚 {f['case']} · 🔎 Check: {f['check']}</span></div>",
                    unsafe_allow_html=True)
with fr:
    st.markdown(f"#### Integrity multiplier {tag('syl', 'NEW METRIC')}", unsafe_allow_html=True)
    st.caption("PD models trust the statements; forensic evidence lifts PD when they shouldn't be trusted.")
    for k_, (up_, lab) in C.INTEGRITY_UPLIFTS.items():
        on = a["integrity"]["fired"].get(k_)
        st.markdown(f"{'🔴' if on else '⚪'} {lab} &nbsp; <span class='s'>+{up_:.1f}</span>", unsafe_allow_html=True)
    st.markdown(f"**Multiplier = {a['integrity']['multiplier']:.1f}** → IA-PD {fmt(b['base_pd'], 'pd')} × "
                f"{a['integrity']['multiplier']:.1f} = **{fmt(b['ia_pd'], 'pd')}**")
    if a["covenants"]:
        st.markdown("#### Recommended covenants")
        st.dataframe(pd.DataFrame(a["covenants"]), hide_index=True, width="stretch")

tabs = st.tabs(["📐 Ratios by session", "🧪 Forensic", "📉 Distress & PD", "🌪 Stress", "👥 Peers", "🤖 AI analyst", "📘 Method"])

# ---- Ratios
with tabs[0]:
    rt = a["ratio_table"]
    years = list(rt.columns)
    for fam in FAMILIES:
        regs = [x for x in REG if x.family == fam]
        st.markdown(f"**{fam}**", unsafe_allow_html=True)
        rows = []
        for x in regs:
            cur = rt.loc[x.key, years[-1]] if x.key in rt.index else float("nan")
            lt = light(x.key, cur)
            rows.append({"": {"green": "🟢", "amber": "🟡", "red": "🔴", "grey": "⚪"}[lt], "Ratio": x.name,
                         **{f"FY{y}": fmt(rt.loc[x.key, y] if x.key in rt.index else float('nan'), x.fmt) for y in years},
                         "Formula": x.formula, "Session": x.session})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Traffic lights use thresholds from the course slides where given (e.g. CCE >80% strong, <40% major concern; "
               "Sloan 5% / 10%). Debt-service ratios use recurring earnings (one-time items removed).")

# ---- Forensic
with tabs[1]:
    integ = a["integrity"]
    f1, f2, f3 = st.columns(3)
    with f1:
        bn = integ["beneish"]
        st.markdown(f"**Beneish M-score: {fmt(bn.get('m'))}** {tag('syl', 'S7-8')}", unsafe_allow_html=True)
        comp_ = bn.get("components", {})
        fig = go.Figure(go.Bar(x=[comp_[k] if ok(comp_[k]) else None for k in comp_], y=list(comp_), orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        fig.add_vline(x=1, line=dict(color="#999", dash="dot"))
        fig.update_layout(template="plotly_white", height=260, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Cut-off −2.22. Indices above 1 raise M. " + (f"Imputed: {bn['imputed']}." if bn.get("imputed") else ""))
    with f2:
        st.markdown(f"**Montier C-score: {integ['montier']['score']}/6** {tag('syl', 'S9-10')}", unsafe_allow_html=True)
        for k_, v in integ["montier"]["items"].items():
            st.markdown(f"{'🔴' if v else '⚪'} {k_}")
        st.markdown(f"**Piotroski F-score: {a['piotroski']['score']}/9** {tag('syl', 'S7-8')}", unsafe_allow_html=True)
        for k_, v in a["piotroski"]["items"].items():
            st.markdown(f"{'🟢' if v else '⚪'} {k_}")
    with f3:
        bf = integ["benford"]
        st.markdown(f"**Benford's law (KS test)** {tag('syl', 'S9-12')}", unsafe_allow_html=True)
        if bf.get("actual"):
            fig = go.Figure()
            fig.add_bar(x=list(range(1, 10)), y=[bf["actual"][d] * 100 for d in range(1, 10)], name="Actual", marker_color=BLUE)
            fig.add_scatter(x=list(range(1, 10)), y=[bf["expected"][d] * 100 for d in range(1, 10)], name="Benford", mode="lines+markers",
                            line=dict(color=ORANGE, width=2))
            fig.update_layout(template="plotly_white", height=220, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25),
                              yaxis_title="% of numbers", xaxis_title="first digit")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"KS {bf['ks']:.3f} vs cut-off 1.36/√n = {bf['cutoff']:.3f} (n={bf['n']}) → "
                       f"{'unusual pattern: look closer' if bf['flag'] else 'consistent with Benford'}. Informational only.")
    g1, g2, g3, g4 = st.columns(4)
    rem = a["rem"]
    g1.markdown(card("Real earnings mgmt (aggregate)", fmt(rem.get("aggregate"), "pct"), "−Ab_CFO + Ab_PROD − Ab_DISX; >0 = income-increasing",
                     tag("syl", "S11-12")), unsafe_allow_html=True)
    vel = a["velocity"]
    g2.markdown(card("Behavioral velocity", fmt(vel.get("max"), "pct"), f"fastest vs sales: {vel.get('driver') or '–'}",
                     tag("syl", "Prof's signal")), unsafe_allow_html=True)
    g3.markdown(card("Liquidity-to-Profitability", fmt(a["lpr"], "x"), "3-yr CFO / PAT", tag("syl", "Prof's signal")), unsafe_allow_html=True)
    g4.markdown(card("One-time items / PBT", fmt(r["one_off_share"], "pct"), "classification shifting check", tag("syl", "S1-2, 11-12")),
                unsafe_allow_html=True)

# ---- Distress & PD
with tabs[2]:
    d = b["distress"]
    rows = [["Altman " + d["altman_model"], fmt(d["altman"]), d["altman_zone"], "S7-8"],
            ["Ohlson O (2-yr default probability)", fmt(d["ohlson_p"], "pct"), "> 50% danger", "S9-10"],
            ["Zmijewski (probability)", fmt(d["zmijewski_p"], "pct"), "> 50% danger", "S11-12"],
            ["Springate", fmt(d["springate"]), "< 0.862 danger", "S11-12"],
            ["Fulmer H", fmt(d["fulmer"]), "< 0 danger", "S11-12"],
            ["Kaplan-Zingales (financing constraint)", fmt(d["kz"]), "higher = more constrained", "S11-12"]]
    st.markdown(f"**Distress models — {d['votes_n']} of 5 in danger zone** {tag('syl', 'S7-12')}", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Value", "Rule", "Session"]), hide_index=True, width="stretch")
    if ext and cal:
        st.markdown(f"**Calibrated PD & implied rating** {tag('ext')}", unsafe_allow_html=True)
        x1, x2, x3 = st.columns(3)
        x1.markdown(card("Accounting view (Altman EM score)", fmt(cal["accounting"]["em_score"]),
                         f"→ {cal['accounting']['rating']} (Z'' + 3.25 → Altman bond-rating equivalent)"), unsafe_allow_html=True)
        mk = cal["market"]
        x2.markdown(card("Market view (Merton distance-to-default)", fmt(mk.get("dd")),
                         f"→ {mk.get('rating') or '–'} · equity vol {fmt(mk.get('sigma_e'), 'pct')}"), unsafe_allow_html=True)
        x3.markdown(card("Blended implied rating", cal["implied_rating"],
                         f"PD {fmt(b['base_pd'], 'pd')} = Indian 1-yr default rate (CARE, FY12-22)"), unsafe_allow_html=True)
        if cal["accounting"]["rating"] and mk.get("rating"):
            from calibration import RATING_ORDER
            gap = abs(RATING_ORDER.index(cal["accounting"]["rating"]) - RATING_ORDER.index(mk["rating"]))
            if gap >= 6:
                st.warning(f"Accounting and market views disagree by {gap} notches: the market may be pricing support or "
                           "growth the statements don't show, or the statements may be lagging. Analyst review needed.")
    st.markdown("**PD trend (each year uses only data available then)**")
    tr = []
    for y in list(comp.fin.index)[1:]:
        ay = assess(comp, ead_in, ten_in, gov, year=y, mode=mode, scenarios=SCEN)
        tr.append({"FY": f"FY{y}", "Base PD": ay["scenarios"]["Base"]["base_pd"] * 100, "IA-PD": ay["scenarios"]["Base"]["ia_pd"] * 100,
                   "stage": ay["stage"]})
    trd = pd.DataFrame(tr)
    fig = go.Figure()
    fig.add_scatter(x=trd["FY"], y=trd["Base PD"], name="Base PD", mode="lines+markers", line=dict(color=GREY, width=2))
    fig.add_scatter(x=trd["FY"], y=trd["IA-PD"], name="Integrity-adjusted PD", mode="lines+markers+text", line=dict(color=BLUE, width=2),
                    text=[f"Stage {s}" if ext else f"Class {s}" for s in trd["stage"]], textposition="top center")
    fig.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="% (12-month)",
                      legend=dict(orientation="h", y=-0.2), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    if ok(a["prev_ia_pd"]) and a["prev_ia_pd"] > 0 and b["ia_pd"] / a["prev_ia_pd"] >= 2:
        st.error(f"PD trigger: integrity-adjusted PD rose {b['ia_pd'] / a['prev_ia_pd']:.1f}× in a year.")

# ---- Stress
with tabs[3]:
    st.markdown("Scenarios come from the sidebar sliders; each one re-runs the ratios, distress models, PD and LGD.")
    rows = []
    for name, s_ in a["scenarios"].items():
        rows.append({"Scenario": name, "Weight": f"{s_['weight']:.0%}", "EBITDA shock": f"{SCEN[name]['ebitda_shock']:+.0%}",
                     "Rate shock": f"+{SCEN[name]['rate_shock'] * 10000:.0f} bp", "Distress votes": s_["distress"]["votes_n"],
                     "IA-PD": fmt(s_["ia_pd"], "pd"), "PD over horizon": fmt(s_["pd_horizon"], "pd"), "LGD": fmt(s_["lgd"], "pct"),
                     "Expected loss": f"₹{s_['ecl'] / 1e7:,.1f} cr"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=list(a["scenarios"]), y=[s_["ecl"] / 1e7 for s_ in a["scenarios"].values()],
                           marker_color=[GOOD, WARN, CRIT], text=[f"₹{s_['ecl'] / 1e7:,.1f} cr" for s_ in a["scenarios"].values()],
                           textposition="outside"))
    fig.add_hline(y=a["ecl"] / 1e7, line=dict(color=BLUE, dash="dot"), annotation_text="probability-weighted")
    fig.update_layout(template="plotly_white", height=300, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="₹ crore")
    st.plotly_chart(fig, width="stretch")

# ---- Peers
with tabs[4]:
    try:
        found = c_peers(sym, comp.industry, comp.market.get("market_cap"))
    except Exception as e:  # noqa: BLE001
        found = []
        st.warning(f"Peer search unavailable ({e}). Add peers manually.")
    st.caption(f"Auto-picked from Yahoo industry '{comp.industry}', nearest market cap. Industry tags are broad, so edit the list.")
    extra = st.text_input("Add peers (NSE symbols, comma-separated)", "")
    extra_l = [s.strip().upper() for s in extra.split(",") if s.strip()]
    chosen = st.multiselect("Peers", list(dict.fromkeys([p["symbol"] for p in found] + extra_l)),
                            default=[p["symbol"] for p in found] + extra_l)
    if chosen and (st.button("Run peer comparison", type="primary") or st.session_state.get(f"pr_{sym}") == tuple(chosen)):
        st.session_state[f"pr_{sym}"] = tuple(chosen)
        with st.spinner("Scoring peers…"):
            pt, pfail = c_peer_table(tuple(chosen), mode)
        if pfail:
            st.warning("Could not load: " + ", ".join(pfail))
        if not pt.empty:
            me = {k: r.get(k) for k in PEER_RATIOS}
            me["ia_pd"] = b["ia_pd"]
            an = anomaly(me, pt)
            st.session_state[f"peerctx_{sym}"] = {"anomaly_index": round(an["index"], 2) if ok(an["index"]) else None,
                                                  "pd_vs_peer_median": round(an["pd_ratio"], 2) if ok(an["pd_ratio"]) else None,
                                                  "outliers": [f"{x['metric']}: {x['verdict']}" for x in an["details"] if x["outlier"]]}
            p1, p2 = st.columns(2)
            p1.markdown(card("Peer Group Anomaly Index", fmt(an["index"]), "mean |robust z| vs peer median; >1.5 unusual",
                             tag("syl", "Prof's signal")), unsafe_allow_html=True)
            p2.markdown(card("IA-PD vs peer median", fmt(an["pd_ratio"], "x"), f"peer median {fmt(an.get('peer_pd_median'), 'pd')}; ≥2× = trigger",
                             tag("syl", "PD trigger")), unsafe_allow_html=True)
            det = pd.DataFrame(an["details"])
            if len(det):
                fm = {x.key: x.fmt for x in REG}
                det["company"] = [fmt(v, fm.get(k, "num")) for v, k in zip(det["company"], det["key"])]
                det["peer_median"] = [fmt(v, fm.get(k, "num")) for v, k in zip(det["peer_median"], det["key"])]
                det["z"] = det["z"].map(lambda v: f"{v:+.1f}")
                det["outlier"] = det["outlier"].map(lambda v: "⚠" if v else "")
                st.dataframe(det.drop(columns=["key"]), hide_index=True, width="stretch")
            pv = pt.copy()
            pv["ia_pd"] = pv["ia_pd"].map(lambda v: fmt(v, "pd"))
            for k_ in PEER_RATIOS:
                pv[k_] = [fmt(v, {x.key: x.fmt for x in REG}.get(k_, "num")) for v in pv[k_]]
            st.dataframe(pv.drop(columns=["symbol"]).rename(columns={k: v[0] for k, v in PEER_RATIOS.items()}), hide_index=True, width="stretch")

# ---- AI
with tabs[5]:
    ctx = ai.borrower_context(a, st.session_state.get(f"peerctx_{sym}"))
    st.caption("The AI receives only the engine's numbers (see JSON below) and may not calculate. Every number it writes is checked.")
    nk = f"note_{sym}_{mode}"
    if st.button("Write risk-committee note", type="primary"):
        if key:
            try:
                with st.spinner("Gemini is drafting…"):
                    st.session_state[nk] = ai.borrower_note(ctx, key)
            except Exception as e:  # noqa: BLE001
                st.error(f"AI unavailable: {e}")
                st.session_state[nk] = ai.rule_summary(ctx)
        else:
            st.session_state[nk] = ai.rule_summary(ctx)
    if nk in st.session_state:
        st.markdown(st.session_state[nk])
        chk = ai.check_numbers(st.session_state[nk], ctx)
        if chk["checked"]:
            (st.warning if chk["unmatched"] else st.success)(
                f"Number check: {chk['matched']}/{chk['checked']} numbers match the engine"
                + (f"; not found in engine data: {', '.join(chk['unmatched'])}" if chk["unmatched"] else "."))
    st.divider()
    n1, n2 = st.columns(2)
    with n1:
        st.markdown(f"**News sentiment scan** {tag('ext')}", unsafe_allow_html=True)
        if not ext:
            st.caption("Switch on extensions in the sidebar to use this.")
        elif st.button("Scan recent news"):
            try:
                items = ai.fetch_news(sym)
                if not items:
                    st.info("No recent headlines on Yahoo Finance.")
                elif key:
                    lab = ai.classify_news(comp.name, items, key)
                    neg = [x for x in lab if x.get("sentiment") == "negative"]
                    st.markdown(f"{len(neg)} of {len(lab)} headlines credit-negative.")
                    for x in lab:
                        ic = {"negative": "🔴", "positive": "🟢"}.get(x.get("sentiment"), "⚪")
                        st.markdown(f"{ic} **{x['title']}** <span class='s'>({x['date']} · {x.get('category', '')}) {x.get('why', '')}</span>",
                                    unsafe_allow_html=True)
                else:
                    st.info("Headlines found but no Gemini key to classify them:")
                    for x in items:
                        st.markdown(f"- {x['title']} ({x['date']})")
            except Exception as e:  # noqa: BLE001
                st.error(f"News unavailable: {e}")
    with n2:
        st.markdown(f"**Annual-report reader** {tag('syl', 'S9-14 audit & RPT')}", unsafe_allow_html=True)
        pdf = st.file_uploader("Upload the annual report PDF", type="pdf", key=f"ar_{sym}")
        if pdf is not None and st.button("Extract audit & borrowing facts"):
            if not key:
                st.info("Needs a Gemini key.")
            else:
                with st.spinner("Reading the report (large PDFs take ~1 min)…"):
                    text, n = ai.pdf_text(pdf)
                    res = ai.read_annual_report(text, key)
                st.caption(f"{n} pages read; only audit, borrowing, related-party and contingent-liability passages were sent to the AI.")
                st.json(res)
                op = str(res.get("audit_opinion") or "").lower()
                if any(w in op for w in ("qualified", "adverse", "disclaimer")) and "unmodified" not in op:
                    st.error("Audit opinion is modified: tick the governance box above to apply the integrity uplift.")
    st.divider()
    ck = f"chat_{sym}_{mode}"
    st.session_state.setdefault(ck, [])
    for m in st.session_state[ck]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if qn := st.chat_input("Ask about this borrower's risk…", disabled=not key):
        st.session_state[ck].append({"role": "user", "content": qn})
        try:
            ans = ai.answer(qn, ctx, st.session_state[ck], key)
            chk = ai.check_numbers(ans, ctx)
            if chk["unmatched"]:
                ans += f"\n\n_⚠ Number check: {', '.join(chk['unmatched'])} not in engine data._"
        except Exception as e:  # noqa: BLE001
            ans = f"AI unavailable: {e}"
        st.session_state[ck].append({"role": "assistant", "content": ans})
        st.rerun()
    with st.expander("Data sent to the AI (JSON)"):
        st.json(ctx)

# ---- Method
with tabs[6]:
    st.markdown(f"""
**Decision chain** · ratios {tag('syl', 'S1-8')} → forensic models {tag('syl', 'S7-14')} → distress models → **base PD** →
× **integrity multiplier** {tag('syl', 'new metric')} → **IA-PD** → × **LGD** (asset cover with TACR weights {tag('syl', 'S5-6')}) ×
**exposure** = **expected loss** (Session 1-2 risk manager: *default rate × loss rate*) → stage / risk class → action.

- **Syllabus mode:** base PD = average of Ohlson (logit, 2-year converted to 1-year) and Zmijewski (probit); 12-month expected loss.
- **Extensions** {tag('ext')}: calibrated PD = Altman EM score (Z'' + 3.25) → bond-rating equivalent, blended on the notch scale with a
  Merton distance-to-default band → Indian 1-year default rate (CARE long-run FY2012-22); RBI-style staging with lifetime PD for
  Stage 2/3; HHI concentration; AI news scan.
- **Integrity multiplier:** 1 + uplifts: """ + "; ".join(f"{v[1]} (+{v[0]})" for v in C.INTEGRITY_UPLIFTS.values()) + """.
- **Stage 3** needs hard evidence (negative net worth with EBIT below interest, or a reported default). **Stage 2**: IA-PD > 10%,
  PD doubled in a year, ≥3 distress models in danger, forensic combinations, negative net worth or 2 years of EBIT below interest.
- **LGD** = 1 − min(1, recovery ÷ debt); recovery = cash 100% + debtors 80% + stock 40% + PPE 50%; bounded 10-90%.
- **Benford** is informational only (statement line items are not transaction data).
""", unsafe_allow_html=True)
    st.markdown("**Default-rate table (extension)**")
    st.dataframe(pd.DataFrame([DEFAULT_RATE]).T.rename(columns={0: "1-yr default rate"}).T, width="stretch")
    st.markdown("**Distance-to-default bands (extension, illustrative)**: " + ", ".join(f"DD ≥ {lo:g} → {r}" for lo, r in DD_BANDS[:-1]))
    st.download_button("Download this borrower's ratio table (CSV)", a["ratio_table"].to_csv(), f"{sym}_ratios.csv")

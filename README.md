# RiskLens

**Portfolio credit-risk monitor for bank risk managers.** How much can we lose, where would it come from, and what should we do about it?

RiskLens scores a loan book of NSE/BSE-listed borrowers on live public data and turns forensic accounting into rupees: when a borrower's accounts look managed, its default probability goes up, and so does the expected loss you provision for.

## What it does

- **Portfolio view**: expected loss, severe-case loss and the 1-in-100-year loss; concentration by borrower and sector; four risk-appetite limits; who needs attention now and why.
- **Borrower deep dive**: 54 ratios, a 7-step liquidity diagnostic, DuPont, Beneish, Montier, Piotroski, Sloan, Benford, fund-diversion checks and the fraud triangle; six bankruptcy models; covenants tied to the weakest ratios; a time machine that re-scores past years without look-ahead.
- **Integrity-adjusted default probability**: bankruptcy models trust the accounts; RiskLens multiplies the probability up when forensic tests say the accounts may flatter the borrower.
- **Risk lab**: a bad-year simulation (one-factor model with Basel II asset correlation), the sensitivity of expected loss to every assumption, and standard vs India-calibrated models side by side.
- **AI analyst** (Gemini): committee notes, portfolio briefings, annual-report reading and Q&A. Every number the AI writes is checked against the model before it is shown.
- **Committee pack**: Excel, PDF and a print-ready committee view.

## Models

| | Standard (default) | India-calibrated |
|---|---|---|
| Default probability | Average of Ohlson (12-month) and Zmijewski | Implied rating from Altman EM-score and Merton distance-to-default → Indian rating-agency default rates |
| Status | Risk class 1 / 2 / 3 | RBI expected-credit-loss stage 1 / 2 / 3, lifetime loss for stages 2 and 3 |

Loss given default uses realisable asset values (cash 100%, receivables 80%, inventory 40%, plant 50%), bounded at 10-90%. All assumptions are editable in `config.py` and visible on the Methodology page.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Optional AI features: create `.streamlit/secrets.toml` (never commit it) with `GEMINI_API_KEY = "..."`. On Streamlit Cloud, add it under Settings → Secrets.

## Your loan book

Upload a CSV with columns `symbol,exposure_cr,tenor_years` (e.g. `TATASTEEL.NS,900,5`) on the *Loan book & settings* page. A 15-borrower demo portfolio with illustrative exposures is pre-loaded.

`snapshot.json` holds saved results for the demo portfolio so the dashboard opens instantly; rebuild it with `python make_snapshot.py`.

## Scope

Non-financial companies listed on NSE or BSE. Banks, NBFCs and insurers need different models and are excluded. Forensic signals indicate where to look closer; they are not proof of wrongdoing.

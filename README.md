# RiskLens: integrity-adjusted credit-loss monitor
For a bank's **risk manager** ("How much can we lose?"). It scores a loan book of NSE/BSE borrowers on live public data:
FSAFA course ratios (liquidity, solvency, DuPont, earnings quality, growth) → forensic models (Beneish, Montier, Piotroski,
Benford-KS, REM, professor's EWS signals) → distress models (Altman, Ohlson, Zmijewski, Springate, Fulmer, KZ) → base PD
× **integrity multiplier** = integrity-adjusted PD → × LGD (asset cover, TACR weights) × exposure = expected loss → risk class / stage → action.

A toggle switches between **Syllabus only** and **Syllabus + extensions** (calibrated PD and implied rating via Altman EM score + Merton
distance-to-default; RBI-style ECL staging with lifetime PD; HHI; AI news scan).

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
## Gemini key (AI features)
Create `.streamlit/secrets.toml` (never commit it) with `GEMINI_API_KEY = "..."`. On Streamlit Cloud, paste it under Settings → Secrets.

## Loan book CSV
Columns: `symbol,exposure_cr,tenor_years` (e.g. `TATASTEEL.NS,900,5`). A sample book with illustrative exposures is pre-loaded.

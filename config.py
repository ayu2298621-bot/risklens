"""RiskLens: every assumption in one place (shown in the app's Methodology tab)."""

# ---------------- Market inputs (Dec 2026) ----------------
RISK_FREE_RATE = 0.072        # India 10Y G-sec ~7.20% (Nov 2026)
EQUITY_RISK_PREMIUM = 0.0692  # Damodaran India ERP, Jul 2026
MARKET_INDEX = "^NSEI"
FX_TICKER = "INR=X"
FX_FALLBACK = 88.0
DEFAULT_TAX_RATE = 0.25

# ---------------- Ohlson size term ----------------
# Ohlson (1980): log(total assets in USD mn / GNP price index, 1968=100). [ASSUMPTION] US GDP
# deflator rebased to 1968=100 is ~580 in 2026; INR converted at the live rate.
GNP_PRICE_INDEX = 580.0

# ---------------- Sector rules ----------------
FINANCIAL_SECTORS = {"Financial Services"}
SERVICE_SECTORS = {"Technology", "Communication Services", "Real Estate"}   # Altman Z'' instead of Z

# ---------------- Realisable-value weights (Session 5-6 TACR slide) ----------------
REALISABLE = {"cash": 1.00, "receivables": 0.80, "inventory": 0.40}
PPE_RECOVERY = 0.50          # [ASSUMPTION] for LGD only
LGD_FLOOR, LGD_CAP = 0.10, 0.90

# ---------------- Integrity multiplier (new metric) ----------------
# IA-PD = min(1, base PD x multiplier); multiplier = 1 + sum of uplifts that fire. [ASSUMPTION]
INTEGRITY_UPLIFTS = {
    "m_score": (0.5, "Beneish M-score above -2.22 (manipulator zone)"),
    "sloan": (0.3, "Sloan ratio above 10% (accrual-driven profits)"),
    "c_score": (0.3, "Montier C-score 4 or more"),
    "cfo_gap": (0.5, "Negative CFO with positive profit in 2 of last 3 years"),
    # Benford is shown as an informational 'where to look' flag only (Session 9-10: "Benford is not a
    # fraud detector"); statement line items are not transaction-level data, so it does not move PD.
    "audit": (0.5, "Qualified/adverse opinion or auditor resignation"),
}

# ---------------- Staging (ECL-style) ----------------
STAGE2_PD_ABS = 0.10        # IA-PD (12m) above 10%
STAGE2_PD_MULT = 2.0        # or IA-PD doubled vs a year ago ...
STAGE2_PD_MIN_CHANGE = 0.02 # ... by at least 2 percentage points
STAGE2_DISTRESS_VOTES = 3   # or >=3 distress models in danger zone

# ---------------- Scenarios (probability-weighted ECL) ----------------
SCENARIOS = {
    "Base": {"weight": 0.60, "ebitda_shock": 0.0, "rate_shock": 0.0, "collection_haircut": 0.0},
    "Adverse": {"weight": 0.30, "ebitda_shock": -0.20, "rate_shock": 0.02, "collection_haircut": 0.0},
    "Severe": {"weight": 0.10, "ebitda_shock": -0.40, "rate_shock": 0.03, "collection_haircut": 0.20},
}

# ---------------- Sample loan book (ILLUSTRATIVE exposures, not real loans) ----------------
SAMPLE_BOOK = [
    # symbol, exposure Rs crore, remaining tenor (years)
    ("HINDUNILVR.NS", 300, 3), ("ULTRACEMCO.NS", 600, 5), ("TATASTEEL.NS", 900, 5),
    ("JSWSTEEL.NS", 800, 5), ("TMPV.NS", 500, 4), ("INDIGO.NS", 400, 4),
    ("DLF.NS", 450, 4), ("GMRAIRPORT.NS", 700, 7), ("IRB.NS", 550, 7),
    ("DBL.NS", 250, 3), ("SUZLON.NS", 300, 3), ("RAJESHEXPO.NS", 200, 2),
    ("ZEEL.NS", 200, 3), ("OLAELEC.NS", 250, 3), ("IDEA.NS", 600, 5),
]

CRORE = 1e7

# Fallback labels for the sample book when Yahoo's profile lookup is rate-limited
KNOWN_NAMES = {
    "HINDUNILVR.NS": ("Hindustan Unilever Limited", "Consumer Defensive", "Household & Personal Products"),
    "ULTRACEMCO.NS": ("UltraTech Cement Limited", "Basic Materials", "Building Materials"),
    "TATASTEEL.NS": ("Tata Steel Limited", "Basic Materials", "Steel"),
    "JSWSTEEL.NS": ("JSW Steel Limited", "Basic Materials", "Steel"),
    "TMPV.NS": ("Tata Motors Passenger Vehicles Limited", "Consumer Cyclical", "Auto Manufacturers"),
    "INDIGO.NS": ("InterGlobe Aviation Limited", "Industrials", "Airlines"),
    "DLF.NS": ("DLF Limited", "Real Estate", "Real Estate - Development"),
    "GMRAIRPORT.NS": ("GMR Airports Limited", "Industrials", "Airports & Air Services"),
    "IRB.NS": ("IRB Infrastructure Developers Limited", "Industrials", "Infrastructure Operations"),
    "DBL.NS": ("Dilip Buildcon Limited", "Industrials", "Engineering & Construction"),
    "SUZLON.NS": ("Suzlon Energy Limited", "Industrials", "Specialty Industrial Machinery"),
    "RAJESHEXPO.NS": ("Rajesh Exports Limited", "Consumer Cyclical", "Luxury Goods"),
    "ZEEL.NS": ("Zee Entertainment Enterprises Limited", "Communication Services", "Entertainment"),
    "OLAELEC.NS": ("Ola Electric Mobility Limited", "Consumer Cyclical", "Auto Manufacturers"),
    "IDEA.NS": ("Vodafone Idea Limited", "Communication Services", "Telecom Services"),
}

# LLCR proxy (Session 5-6): discount CFO over this many years at the borrower cost of debt (fallback rate)
LLCR_YEARS = 5
LLCR_RATE = 0.09

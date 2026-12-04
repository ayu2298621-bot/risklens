"""Build snapshot.json: the default loan book scored in both modes, so the dashboard can show
results instantly while live data loads. Run:  python make_snapshot.py"""
import datetime as dt
import json
import math

import config as C
import risklab as R
from data import fetch
from portfolio import run_book

BOOK = [(s, float(e), float(t)) for s, e, t in C.SAMPLE_BOOK]


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        return clean(v.item())
    return v


def main():
    comps = {}
    for s, _, _ in BOOK:
        for _ in range(3):
            try:
                comps[s] = fetch(s)
                break
            except Exception:  # noqa: BLE001
                pass
    asof = (dt.datetime.utcnow() + dt.timedelta(hours=5, minutes=30)).strftime("%d %b %Y, %H:%M IST")
    out = {"asof": asof, "book": BOOK, "modes": {}}
    for mode in ("syllabus", "extended"):
        df, failed = run_book(BOOK, workers=1, mode=mode, scenarios=C.SCENARIOS, fetcher=lambda s: comps[s])
        df = df.drop(columns=["_company"], errors="ignore")
        base, sens = R.sensitivity(comps, BOOK, mode, C.SCENARIOS)
        out["modes"][mode] = {"df": [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")],
                              "failed": failed,
                              "sens": {"base": base, "rows": [{k: clean(v) for k, v in r.items()} for r in sens.to_dict("records")]}}
        print(mode, len(df), "scored,", len(failed), "failed")
    json.dump(out, open("snapshot.json", "w"))
    print("snapshot.json written", asof)


if __name__ == "__main__":
    main()

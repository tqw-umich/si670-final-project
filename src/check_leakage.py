"""Leakage check for the test snapshot (Section 3.3 of the report).

We delete every citation, survey, penalty and ownership record dated on or after
the test cutoff, rebuild the test snapshot, and compare it with the normal one.
If the features only use past data, all 48 features stay the same.
If the labels only use future data, the number of positive labels drops to zero.

Usage:  python src/check_leakage.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
import models as M  # noqa: E402
from config import TEST_CUTOFF  # noqa: E402


def main():
    cutoff = pd.Timestamp(TEST_CUTOFF)
    raw = F.load_raw()
    full = F.build_snapshot(raw, cutoff)

    cut = dict(raw)
    for key, date_col in [("cit", "date"), ("surv", "date"), ("pen", "date"), ("own", "assoc_date")]:
        cut[key] = raw[key][~(raw[key][date_col] >= cutoff)]
    past_only = F.build_snapshot(cut, cutoff)

    cols = M.feature_columns(full)
    a = full[cols].sort_index()
    b = past_only[cols].loc[a.index]
    changed = [c for c in cols if not a[c].equals(b[c])]

    print(f"features compared: {len(cols)}")
    print(f"features that changed after deleting future records: {len(changed)} {changed}")
    print(f"positive labels: normal = {int(full['y'].sum())}, past data only = {int(past_only['y'].sum())}")
    ok = not changed and past_only["y"].sum() == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

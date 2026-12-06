"""Load CMS files and build one row per nursing home for a given snapshot.

Every feature uses only records dated before the cutoff.
The label uses citations dated in the 12 months starting at the cutoff.
"""
import numpy as np
import pandas as pd

from config import (DATA_DIR, CITATION_FILES, SURVEY_DATE_FILES, PENALTY_FILES,
                    PROVIDER_FILE, OWNERSHIP_FILE, QM_MDS_FILE, QM_CLAIMS_FILE,
                    IJ_CODES, HARM_CODES, SQC_SEVERITIES, SQC_CATEGORIES,
                    SEVERITY_POINTS, SQC_POINTS)

CCN = "CMS Certification Number (CCN)"


# ---------------------------------------------------------------- loading
def load_citations():
    frames = []
    # CITATION_FILES is ordered old -> new. We read the newest release first,
    # so that when a citation is in both releases we keep the newer record.
    for f in reversed(CITATION_FILES):
        d = pd.read_csv(DATA_DIR / f, dtype=str,
                        usecols=[CCN, "Survey Date", "Deficiency Tag Number",
                                 "Deficiency Category", "Scope Severity Code",
                                 "Standard Deficiency", "Complaint Deficiency",
                                 "Infection Control Inspection Deficiency"])
        frames.append(d)
    c = pd.concat(frames, ignore_index=True)
    c.columns = ["ccn", "date", "category", "tag", "ss", "standard", "complaint", "infection"]
    # One citation = one home + survey date + deficiency tag (unique within each
    # release). Between releases, CMS sometimes changes the standard/complaint flag
    # or the severity (after a dispute), so we match on these three fields only
    # and keep the newer release's version.
    c = c.drop_duplicates(["ccn", "date", "tag"], keep="first")
    c["date"] = pd.to_datetime(c["date"])
    c["is_ij"] = c["ss"].isin(IJ_CODES)
    c["is_harm"] = c["ss"].isin(HARM_CODES)
    c["is_sqc"] = c["ss"].isin(SQC_SEVERITIES) & c["category"].isin(SQC_CATEGORIES)
    c["is_abuse"] = c["category"].str.startswith("Freedom from Abuse")
    c["is_complaint"] = c["complaint"] == "Y"
    c["is_standard"] = c["standard"] == "Y"
    c["is_infection"] = c["infection"] == "Y"
    pts = c["ss"].map(SEVERITY_POINTS).fillna(0)
    sqc_pts = c["ss"].map(SQC_POINTS)
    c["points"] = np.where(c["is_sqc"] & sqc_pts.notna(), sqc_pts, pts)
    return c


def load_surveys():
    s = pd.concat([pd.read_csv(DATA_DIR / f, dtype=str) for f in SURVEY_DATE_FILES])
    s = s[[CCN, "Survey Date", "Type of Survey"]]
    s.columns = ["ccn", "date", "type"]
    s = s.drop_duplicates()
    s["date"] = pd.to_datetime(s["date"])
    s = s[s["type"].str.startswith("Health") | (s["type"] == "Infection Control")]
    return s


def load_penalties():
    p = pd.concat([pd.read_csv(DATA_DIR / f, dtype=str) for f in PENALTY_FILES])
    p = p[[CCN, "Penalty Date", "Penalty Type", "Fine Amount"]]
    p.columns = ["ccn", "date", "ptype", "amount"]
    p = p.drop_duplicates()
    p["date"] = pd.to_datetime(p["date"])
    p["amount"] = pd.to_numeric(p["amount"], errors="coerce").fillna(0)
    return p


def load_provider():
    p = pd.read_csv(DATA_DIR / PROVIDER_FILE, dtype=str)
    p = p.rename(columns={CCN: "ccn"})
    p["first_approved"] = pd.to_datetime(
        p["Date First Approved to Provide Medicare and Medicaid Services"], errors="coerce")
    return p


def load_ownership():
    o = pd.read_csv(DATA_DIR / OWNERSHIP_FILE, dtype=str)
    o = o.rename(columns={CCN: "ccn"})
    o["assoc_date"] = pd.to_datetime(
        o["Association Date"].str.replace("since ", "", regex=False),
        format="%m/%d/%Y", errors="coerce")
    o["is_owner"] = o["Role played by Owner or Manager in Facility"].str.contains("OWNERSHIP", na=False)
    return o


def load_raw():
    return {"cit": load_citations(), "surv": load_surveys(), "pen": load_penalties(),
            "prov": load_provider(), "own": load_ownership()}


# ---------------------------------------------------------------- helpers
def _window(df, cutoff, months_back):
    start = cutoff - pd.DateOffset(months=months_back)
    return df[(df["date"] >= start) & (df["date"] < cutoff)]


def _count(df, name, mask=None):
    if mask is not None:
        df = df[mask]
    return df.groupby("ccn").size().rename(name)


# ---------------------------------------------------------------- snapshot
def build_snapshot(raw, cutoff):
    """Return one row per home: features (pre-cutoff) + labels (next 12 months)."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.DateOffset(months=12)
    cit, surv, pen, prov, own = (raw[k] for k in ["cit", "surv", "pen", "prov", "own"])

    # population: homes certified before the cutoff
    base = prov[prov["first_approved"] < cutoff][["ccn"]].copy().set_index("ccn")

    # ---- labels
    fut = cit[(cit["date"] >= cutoff) & (cit["date"] < end)]
    ij_homes = set(fut.loc[fut["is_ij"], "ccn"])
    base["y"] = base.index.isin(ij_homes).astype(int)
    fut_s = surv[(surv["date"] >= cutoff) & (surv["date"] < end)]
    base["inspected"] = base.index.isin(set(fut_s["ccn"])).astype(int)

    feats = [base]
    # ---- citation history
    for m in (12, 24):
        w = _window(cit, cutoff, m)
        feats += [
            _count(w, f"n_cit_{m}m"),
            _count(w, f"n_ij_{m}m", w["is_ij"]),
            _count(w, f"n_harm_{m}m", w["is_harm"]),
            _count(w, f"n_complaint_cit_{m}m", w["is_complaint"]),
            _count(w, f"n_abuse_{m}m", w["is_abuse"]),
            _count(w, f"n_sqc_{m}m", w["is_sqc"]),
            _count(w, f"n_infection_{m}m", w["is_infection"]),
            w[w["is_ij"]].groupby("ccn")["date"].nunique().rename(f"n_ij_surveys_{m}m"),
        ]
    w24 = _window(cit, cutoff, 24)
    feats.append(_count(w24, "n_ij_complaint_24m", w24["is_ij"] & w24["is_complaint"]))
    feats.append(w24.groupby("ccn")["points"].max().rename("max_points_24m"))

    # weighted health inspection score (approximation of the CMS star formula,
    # which weights cycles 1/2, 1/3, 1/6). Our citation history is complete for
    # only about two years before the training cutoff, so we use two years with
    # weights 3/5 and 2/5 (the first two CMS weights rescaled to sum to 1).
    score = pd.Series(0.0, index=base.index)
    for lo, hi, wt in [(0, 12, 3 / 5), (12, 24, 2 / 5)]:
        ww = cit[(cit["date"] >= cutoff - pd.DateOffset(months=hi)) &
                 (cit["date"] < cutoff - pd.DateOffset(months=lo))]
        score = score.add(ww.groupby("ccn")["points"].sum() * wt, fill_value=0)
    feats.append(score.rename("health_score"))

    last_ij = _window(cit[cit["is_ij"]], cutoff, 24).groupby("ccn")["date"].max()
    feats.append(((cutoff - last_ij).dt.days / 365.25).rename("years_since_last_ij"))

    # ---- survey timing
    ps = surv[surv["date"] < cutoff]
    std = ps[ps["type"] == "Health Standard"]
    last_std = std.groupby("ccn")["date"].max()
    feats.append(((cutoff - last_std).dt.days / 30.44).rename("months_since_std_survey"))
    feats.append(_count(_window(std, cutoff, 24), "n_std_surveys_24m"))
    comp = ps[ps["type"] == "Health Complaint"]
    for m in (12, 24):
        feats.append(_window(comp, cutoff, m).groupby("ccn")["date"].nunique()
                     .rename(f"n_complaint_surveys_{m}m"))

    # citations on the most recent standard survey (the "last survey cycle")
    lc = cit.merge(last_std.rename("last_std_date"), left_on="ccn", right_index=True)
    lc = lc[lc["date"] == lc["last_std_date"]]
    feats += [lc.groupby("ccn").size().rename("n_def_last_std"),
              lc.groupby("ccn")["points"].sum().rename("points_last_std")]

    # ---- penalties (penalty files start in Jan 2023, so use 18 months)
    pw = _window(pen, cutoff, 18)
    feats += [_count(pw, "n_fines_18m", pw["ptype"] == "Fine"),
              np.log1p(pw[pw["ptype"] == "Fine"].groupby("ccn")["amount"].sum()).rename("log_fine_amt_18m"),
              _count(pw, "n_denials_18m", pw["ptype"] == "Payment Denial")]

    # ---- ownership (association dates before cutoff)
    ow = own[own["is_owner"] & (own["assoc_date"] < cutoff)]
    feats += [ow.groupby("ccn")["Owner Name"].nunique().rename("n_owners"),
              ow[ow["Owner Type"] == "Organization"].groupby("ccn")["Owner Name"].nunique().rename("n_org_owners")]
    # new owner = an ownership-role record (not a manager, officer, or director)
    # that started in the 12 months before the cutoff
    recent = ow[ow["assoc_date"] >= cutoff - pd.DateOffset(months=12)]
    feats.append(recent.groupby("ccn").size().gt(0).astype(int).rename("owner_change_12m"))

    df = pd.concat(feats, axis=1).loc[base.index]
    count_cols = [c for c in df.columns if c.startswith("n_") or c in
                  ("health_score", "max_points_24m", "points_last_std", "log_fine_amt_18m", "owner_change_12m")]
    df[count_cols] = df[count_cols].fillna(0)
    df["no_ij_24m"] = df["years_since_last_ij"].isna().astype(int)
    df["years_since_last_ij"] = df["years_since_last_ij"].fillna(2.0)
    df["no_std_survey"] = df["months_since_std_survey"].isna().astype(int)
    df["months_since_std_survey"] = df["months_since_std_survey"].fillna(df["months_since_std_survey"].max())
    df["overdue_15m"] = (df["months_since_std_survey"] > 15).astype(int)

    # ---- structural facility traits (slow-changing; from Dec 2025 provider file)
    p = prov.set_index("ccn").loc[df.index]
    df["beds"] = pd.to_numeric(p["Number of Certified Beds"], errors="coerce")
    df["facility_age_years"] = (cutoff - p["first_approved"]).dt.days / 365.25
    otype = p["Ownership Type"].fillna("")
    df["own_forprofit"] = otype.str.startswith("For profit").astype(int)
    df["own_government"] = otype.str.startswith("Government").astype(int)
    df["urban"] = (p["Urban"] == "Y").astype(int)
    df["in_hospital"] = (p["Provider Resides in Hospital"] == "Y").astype(int)
    df["ccrc"] = (p["Continuing Care Retirement Community"] == "Y").astype(int)
    df["chain_size"] = pd.to_numeric(p["Number of Facilities in Chain"], errors="coerce").fillna(1)
    df["has_family_council"] = p["With a Resident and Family Council"].isin(["Family", "Both"]).astype(int)
    df["medicare_medicaid"] = (p["Provider Type"] == "Medicare and Medicaid").astype(int)
    df["state"] = p["State"]
    chain = p["Chain ID"]

    # ---- group-level history: state and chain IJ rate in the prior 12 months
    has_ij12 = (df["n_ij_12m"] > 0).astype(int)
    df["state_ij_rate_12m"] = has_ij12.groupby(df["state"]).transform("mean")
    g = pd.DataFrame({"chain": chain, "ij": has_ij12})
    tot = g.groupby("chain")["ij"].transform("sum")
    cnt = g.groupby("chain")["ij"].transform("count")
    loo = (tot - g["ij"]) / (cnt - 1)          # leave-one-out chain rate
    df["chain_ij_rate_12m"] = loo.where(cnt > 1).fillna(has_ij12.mean())
    df["beds"] = df["beds"].fillna(df["beds"].median())
    return df


# ---------------------------------------------------------------- extended features
def load_extended(index):
    """Staffing, turnover, and quality measures from the Dec 2025 release.

    These cover periods before July 2025 (PBJ staffing Q2 2025, MDS measures
    2024Q3-2025Q2, claims measures 2024Q2-2025Q1), so they are pre-cutoff
    for the test snapshot only. We use them only in the test-year experiment.
    The health inspection and overall star ratings are excluded because they
    include surveys after July 2025.
    """
    p = load_provider().set_index("ccn").loc[index]
    cols = {
        "Reported Total Nurse Staffing Hours per Resident per Day": "hprd_total",
        "Reported RN Staffing Hours per Resident per Day": "hprd_rn",
        "Reported Nurse Aide Staffing Hours per Resident per Day": "hprd_aide",
        "Total number of nurse staff hours per resident per day on the weekend": "hprd_weekend",
        "Total nursing staff turnover": "turnover_nurse",
        "Registered Nurse turnover": "turnover_rn",
        "Number of administrators who have left the nursing home": "admin_left",
        "Nursing Case-Mix Index": "case_mix",
        "Staffing Rating": "staffing_rating",
        "QM Rating": "qm_rating",
        "Average Number of Residents per Day": "avg_residents",
    }
    ext = p[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    ext["occupancy"] = ext.pop("avg_residents") / pd.to_numeric(p["Number of Certified Beds"], errors="coerce")

    mds = pd.read_csv(DATA_DIR / QM_MDS_FILE, dtype=str).rename(columns={CCN: "ccn"})
    mds["v"] = pd.to_numeric(mds["Four Quarter Average Score"], errors="coerce")
    qm = mds.pivot_table(index="ccn", columns="Measure Code", values="v")
    qm.columns = [f"qm_mds_{c}" for c in qm.columns]
    cl = pd.read_csv(DATA_DIR / QM_CLAIMS_FILE, dtype=str).rename(columns={CCN: "ccn"})
    cl["v"] = pd.to_numeric(cl["Adjusted Score"], errors="coerce")
    qc = cl.pivot_table(index="ccn", columns="Measure Code", values="v")
    qc.columns = [f"qm_claims_{c}" for c in qc.columns]
    ext = ext.join(qm).join(qc)
    ext = ext.replace([np.inf, -np.inf], np.nan)
    keep = ext.columns[ext.isna().mean() < 0.30]
    return ext[keep]

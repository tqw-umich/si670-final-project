"""Rule baselines, including our approximation of the CMS Risk-Based Survey rules.

CMS QSO-26-14-NH (revised 2026-09-29), Appendix A lists 11 criteria. A home
qualifies as low risk only if it fails none. We can rebuild 7 of them from
public, pre-cutoff data. Four (staffing waivers, PBJ audit, MDS audit, and the
schizophrenia coding check) are not public, so we skip them.

Higher score = higher predicted risk for every baseline here.
"""
import numpy as np
import pandas as pd

from config import IJ_CODES, HARM_CODES


def star_from_state_rank(health_score, state):
    """Approximate the CMS health inspection star rating.

    CMS ranks homes within each state by weighted deficiency score:
    best 10% -> 5 stars, the middle 70% split equally into 4, 3, and 2 stars
    (23.33% each), and the worst 20% -> 1 star.
    """
    pct = health_score.groupby(state).rank(pct=True, method="average")
    return pd.cut(pct, [0, 0.10, 0.3333, 0.5667, 0.80, 1.0001],
                  labels=[5, 4, 3, 2, 1]).astype(int)


def last_cycle_serious(raw, df, cutoff):
    """1 if any harm (G-I), IJ (J-L), or SQC citation on the last standard
    survey or in any survey in the 12 months before the cutoff."""
    cutoff = pd.Timestamp(cutoff)
    cit = raw["cit"]
    serious = cit[(cit["ss"].isin(IJ_CODES | HARM_CODES) | cit["is_sqc"]) & (cit["date"] < cutoff)]
    surv = raw["surv"]
    last_std = surv[(surv["type"] == "Health Standard") & (surv["date"] < cutoff)].groupby("ccn")["date"].max()
    s = serious.merge(last_std.rename("last_std"), left_on="ccn", right_index=True, how="left")
    hit = (s["date"] == s["last_std"]) | (s["date"] >= cutoff - pd.DateOffset(months=12))
    homes = set(s.loc[hit, "ccn"])
    return pd.Series(df.index.isin(homes).astype(int), index=df.index)


def cms_rbs_rules(raw, df, ext, cutoff):
    """Return a DataFrame of failed-rule flags (1 = fails) and the summary score."""
    health_star = star_from_state_rank(df["health_score"], df["state"])
    staff = ext["staffing_rating"].reindex(df.index)
    qm = ext["qm_rating"].reindex(df.index)
    overall = health_star.copy()
    overall = overall + ((staff >= 4) & (staff > health_star)).astype(int) - (staff == 1).astype(int)
    overall = overall + (qm == 5).astype(int) - (qm == 1).astype(int)
    overall = overall.clip(1, 5)

    state_median = df.groupby("state")["health_score"].transform("median")
    r = pd.DataFrame(index=df.index)
    r["R1_overall_below_5"] = (overall < 5).astype(int)
    r["R2_staffing_below_3"] = (staff.fillna(0) < 3).astype(int)
    r["R3_harm_ij_sqc_last_cycle"] = last_cycle_serious(raw, df, cutoff)
    r["R4_no_std_survey_18m"] = (df["months_since_std_survey"] > 18).astype(int)
    r["R8_health_score_above_state_median"] = (df["health_score"] > state_median).astype(int)
    r["R10_ownership_change"] = df["owner_change_12m"].astype(int)
    r["R11_sff_candidate_proxy"] = (df["health_score"].groupby(df["state"]).rank(pct=True) > 0.95).astype(int)
    n_failed = r.sum(axis=1)
    r["qualifies_low_risk"] = (n_failed == 0).astype(int)
    # ranking score: rules failed, ties broken by health score (tiny weight)
    hs = df["health_score"]
    r["score"] = n_failed + 0.001 * hs / (hs.max() + 1)
    return r


def simple_baselines(df):
    return {
        "Rule: prior IJ (24 mo)": df["n_ij_24m"] + 0.001 * df["health_score"] / (df["health_score"].max() + 1),
        "Rule: health inspection score": df["health_score"],
        "Rule: state IJ rate": df["state_ij_rate_12m"],
    }

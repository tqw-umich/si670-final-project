"""Run the full pipeline: build snapshots, tune models, evaluate, make figures.

Usage:  python src/run_all.py            (about 15 to 40 minutes on a laptop)
        python src/run_all.py --fast     (smaller grids, for a quick check)
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import features as F
import models as M
import rules as R
import figures as G
from config import RESULTS_DIR, TRAIN_CUTOFF, TEST_CUTOFF, RANDOM_STATE

FAST = "--fast" in sys.argv
RESULTS_DIR.mkdir(exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def shrink(grid):
    return {k: v[:1] for k, v in grid.items()} if FAST else grid


def main():
    # ------------------------------------------------ 1. data
    log("loading CMS files")
    raw = F.load_raw()
    train = F.build_snapshot(raw, TRAIN_CUTOFF)
    test = F.build_snapshot(raw, TEST_CUTOFF)
    ext = F.load_extended(test.index)
    train.to_csv(RESULTS_DIR / "snapshot_train.csv")
    test.to_csv(RESULTS_DIR / "snapshot_test.csv")
    summary = {"n_train": len(train), "n_test": len(test),
               "pos_rate_train": train["y"].mean(), "pos_rate_test": test["y"].mean(),
               "inspected_rate_test": test["inspected"].mean(),
               "n_features_core": len(M.feature_columns(train)) }
    log(f"train {train.shape} pos={train.y.mean():.3f} | test {test.shape} pos={test.y.mean():.3f}")

    # ------------------------------------------------ 2. rule baselines (test year)
    rows, scores = [], {}
    for name, s in R.simple_baselines(test).items():
        scores[name] = s
    cms = R.cms_rbs_rules(raw, test, ext, TEST_CUTOFF)
    cms.to_csv(RESULTS_DIR / "cms_rules_test.csv")
    scores["Rule: CMS RBS rules (approx.)"] = cms["score"]
    for name, s in scores.items():
        rows.append({"model": name, "features": "rule", **M.metrics(test["y"], s)})

    # ------------------------------------------------ 3. ML models, time split
    preds = {}
    best_params = {}
    for use_state in (True, False):
        tag = "with state" if use_state else "no state"
        cols = M.feature_columns(train, use_state=use_state)
        Xtr, Xte = train[cols], test[cols]
        for name, (pipe, grid) in M.make_models(Xtr, train["y"]).items():
            log(f"tuning {name} ({tag})")
            gs = M.tune(pipe, shrink(grid), Xtr, train["y"])
            p = gs.predict_proba(Xte)[:, 1]
            preds[(name, tag)] = p
            best_params[f"{name} | {tag}"] = {"params": gs.best_params_, "cv_pr_auc": gs.best_score_}
            cvr = pd.DataFrame(gs.cv_results_)
            keep = [c for c in cvr.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score", "rank_test_score"]
            cvr[keep].to_csv(RESULTS_DIR / f"cv_grid_{name.split()[0].lower()}_{tag.replace(' ', '_')}.csv", index=False)
            rows.append({"model": name, "features": tag, "cv_pr_auc_train": gs.best_score_,
                         **M.metrics(test["y"], p)})
            if use_state:
                joblib.dump(gs.best_estimator_, RESULTS_DIR / f"model_{name.split()[0].lower()}.joblib")
            log(f"  -> test PR AUC {rows[-1]['PR AUC']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "main_results.csv", index=False)
    json.dump(best_params, open(RESULTS_DIR / "best_params.json", "w"), indent=2, default=str)

    # ------------------------------------------------ 4. significance vs best rule
    ml = res[res.features == "with state"].sort_values("PR AUC", ascending=False).iloc[0]
    rule = res[res.features == "rule"].sort_values("PR AUC", ascending=False).iloc[0]
    ci_model, ci_diff = M.bootstrap_ap_diff(test["y"], preds[(ml.model, "with state")], scores[rule.model])
    summary.update({"best_model": ml.model, "best_rule": rule.model,
                    "best_model_pr_auc_ci": list(ci_model), "pr_auc_diff_ci": list(ci_diff)})
    log(f"best model {ml.model} vs {rule.model}: diff CI {ci_diff}")

    # ------------------------------------------------ 5. who the CMS rules call low risk
    q = cms["qualifies_low_risk"] == 1
    p_best = pd.Series(preds[(ml.model, "with state")], index=test.index)
    pct = p_best.rank(pct=True)
    summary["cms_qualify_share"] = q.mean()
    summary["ij_rate_qualifiers"] = test.loc[q, "y"].mean()
    summary["ij_rate_non_qualifiers"] = test.loc[~q, "y"].mean()
    summary["n_qualifiers"] = int(q.sum())
    summary["n_ij_among_qualifiers"] = int(test.loc[q, "y"].sum())
    # if we keep the same number of homes as low risk, but pick them by the model
    k = int(q.sum())
    low_model = p_best.nsmallest(k).index
    summary["ij_rate_model_lowest_same_k"] = test.loc[low_model, "y"].mean()
    summary["overlap_low_risk_sets"] = len(set(low_model) & set(test.index[q])) / k
    fails = cms.drop(columns=["qualifies_low_risk", "score"]).sum(axis=1)
    by_fail = test.groupby(fails.clip(upper=5))["y"].agg(["mean", "size"])
    by_fail.to_csv(RESULTS_DIR / "ij_rate_by_rules_failed.csv")
    rule_rates = {c: {"share_failing": cms[c].mean(),
                      "ij_rate_if_fail": test.loc[cms[c] == 1, "y"].mean(),
                      "ij_rate_if_pass": test.loc[cms[c] == 0, "y"].mean()}
                  for c in cms.columns if c.startswith("R")}
    pd.DataFrame(rule_rates).T.to_csv(RESULTS_DIR / "cms_rule_breakdown.csv")

    # ------------------------------------------------ 6. random 80/20 check + extended features
    log("random 80/20 split on the test-year snapshot")
    full = test.join(ext)
    tr_idx, te_idx = train_test_split(full.index, test_size=0.2, stratify=full["y"],
                                      random_state=RANDOM_STATE)
    rand_rows = []
    for label, extra in [("core features", ()), ("core + staffing/quality", tuple(ext.columns))]:
        cols = M.feature_columns(test, use_state=True) + list(extra)
        X = full[cols]
        for name in ("Logistic regression", "XGBoost"):
            pipe, grid = M.make_models(X.loc[tr_idx], full.loc[tr_idx, "y"])[name]
            gs = M.tune(pipe, shrink(grid), X.loc[tr_idx], full.loc[tr_idx, "y"])
            p = gs.predict_proba(X.loc[te_idx])[:, 1]
            rand_rows.append({"model": name, "features": label, **M.metrics(full.loc[te_idx, "y"], p)})
            log(f"  {name} {label}: PR AUC {rand_rows[-1]['PR AUC']:.3f}")
    pd.DataFrame(rand_rows).to_csv(RESULTS_DIR / "random_split_results.csv", index=False)

    # ------------------------------------------------ 7. two-stage model (selection bias)
    log("two-stage model")
    cols = M.feature_columns(train, use_state=True)
    xgb_params = best_params["XGBoost | with state"]["params"]
    s1, _ = M.make_models(train[cols], train["inspected"])["XGBoost"]
    s1.set_params(**{k: v for k, v in xgb_params.items() if k != "clf__scale_pos_weight"})
    s1.fit(train[cols], train["inspected"])
    insp = train["inspected"] == 1
    s2, _ = M.make_models(train.loc[insp, cols], train.loc[insp, "y"])["XGBoost"]
    s2.set_params(**xgb_params)
    s2.fit(train.loc[insp, cols], train.loc[insp, "y"])
    p_insp = s1.predict_proba(test[cols])[:, 1]
    p_ij_given = s2.predict_proba(test[cols])[:, 1]
    two = p_insp * p_ij_given
    from sklearn.metrics import roc_auc_score
    t_insp = test["inspected"] == 1
    p_xgb = preds[("XGBoost", "with state")]
    two_rows = [
        {"model": "XGBoost (one stage)", "eval set": "all homes", **M.metrics(test["y"], p_xgb)},
        {"model": "Two-stage XGBoost", "eval set": "all homes", **M.metrics(test["y"], two)},
        {"model": "XGBoost (one stage)", "eval set": "inspected homes only",
         **M.metrics(test.loc[t_insp, "y"], p_xgb[t_insp.values])},
        {"model": "Stage 2 only: P(IJ | inspected)", "eval set": "inspected homes only",
         **M.metrics(test.loc[t_insp, "y"], p_ij_given[t_insp.values])},
    ]
    pd.DataFrame(two_rows).to_csv(RESULTS_DIR / "two_stage_results.csv", index=False)
    summary["stage1_roc_auc"] = roc_auc_score(test["inspected"], p_insp)

    # ------------------------------------------------ 7b. history-length check
    # The training snapshot has less complete history 12-24 months back.
    # Refit XGBoost using only features that look back 12 months or less.
    long_cols = [c for c in cols if "24m" in c or "18m" in c or c in
                 ("health_score", "years_since_last_ij", "points_last_std", "n_def_last_std")]
    short = [c for c in cols if c not in long_cols]
    s12, _ = M.make_models(train[short], train["y"])["XGBoost"]
    s12.set_params(**xgb_params)
    s12.fit(train[short], train["y"])
    p12 = s12.predict_proba(test[short])[:, 1]
    hist_rows = [{"features": f"all {len(cols)} features", **M.metrics(test["y"], p_xgb)},
                 {"features": f"only 12-month history ({len(short)} features)", **M.metrics(test["y"], p12)}]
    pd.DataFrame(hist_rows).to_csv(RESULTS_DIR / "history_check_results.csv", index=False)
    summary["mean_cit_12_24m_train"] = float((train.n_cit_24m - train.n_cit_12m).mean())
    summary["mean_cit_12_24m_test"] = float((test.n_cit_24m - test.n_cit_12m).mean())
    summary["mean_cit_12m_train"] = float(train.n_cit_12m.mean())
    summary["mean_cit_12m_test"] = float(test.n_cit_12m.mean())
    summary["n_citations"] = int(len(raw["cit"]))

    # ------------------------------------------------ 8. figures + SHAP
    log("figures and SHAP")
    # the two strongest rules by test PR AUC
    top_rules = res[res.features == "rule"].sort_values("PR AUC", ascending=False)["model"].head(2)
    rule_scores = {m: scores[m] for m in top_rules}
    G.pr_curves(test["y"], {f"{m}": preds[(m, "with state")] for m in
                            ("XGBoost", "Random forest", "Logistic regression")}, rule_scores)
    G.precision_at_k_curve(test["y"], {"XGBoost": p_xgb, **rule_scores})
    G.state_ablation(res)
    G.rules_failed_bar(by_fail)
    shap_top = G.shap_summary(joblib.load(RESULTS_DIR / "model_xgboost.joblib"),
                              test[M.feature_columns(test)])
    shap_top.to_csv(RESULTS_DIR / "shap_top_features.csv")

    json.dump(summary, open(RESULTS_DIR / "summary.json", "w"), indent=2, default=float)
    log("done")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()

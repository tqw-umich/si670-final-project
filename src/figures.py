"""Figures for the poster and report (saved as PNG in figures/)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from config import FIG_DIR

FIG_DIR.mkdir(exist_ok=True)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"XGBoost": "#257de0", "Random forest": "#f47230", "Logistic regression": "#00b894"}
RULE_STYLES = [("#7a7a7a", (0, (5, 3))), ("#3d3d3d", (0, (1, 2)))]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 14, "legend.frameon": False, "savefig.dpi": 220,
})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pr_curves(y, model_scores, rule_scores):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for name, s in model_scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=SERIES[name], lw=2, label=name)
    for (name, s), (c, ls) in zip(rule_scores.items(), RULE_STYLES):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=c, lw=2, ls=ls, label=name.replace("Rule: ", "Rule: "))
    ax.axhline(np.mean(y), color=TEXT2, lw=1)
    ax.text(0.45, np.mean(y) - 0.012, f"base rate (random ranking) = {np.mean(y):.2f}", ha="center",
            va="top", color=TEXT2, fontsize=10)
    ax.set_xlabel("Recall (share of IJ homes found)")
    ax.set_ylabel("Precision (share of flagged homes with IJ)")
    ax.set_title("Precision-recall on the test year")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.8)
    ax.legend(loc="upper right", fontsize=10)
    _save(fig, "pr_curves.png")


def precision_at_k_curve(y, scores):
    y = np.asarray(y)
    fracs = np.linspace(0.01, 0.5, 50)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    styles = [("#257de0", "-")] + RULE_STYLES
    for (name, s), (c, ls) in zip(scores.items(), styles):
        order = np.argsort(-np.asarray(s), kind="stable")
        prec = [y[order[: int(round(len(y) * f))]].mean() for f in fracs]
        ax.plot(fracs * 100, prec, color=c, ls=ls, lw=2, label=name)
    ax.axhline(y.mean(), color=TEXT2, lw=1)
    ax.text(30, y.mean() - 0.008, f"random order = {y.mean():.2f}", color=TEXT2, fontsize=10, va="top")
    ax.axvline(10, color=GRID, lw=1.5)
    ax.text(10.5, 0.015, "top 10%", color=TEXT2, fontsize=10)
    ax.set_xlabel("Share of homes inspected first, ranked by risk (%)")
    ax.set_ylabel("Share of those homes with an IJ citation")
    ax.set_title("If a state inspects the riskiest homes first")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=10)
    _save(fig, "precision_at_k.png")


def state_ablation(res):
    d = res[res.features.isin(["with state", "no state"])]
    piv = d.pivot(index="model", columns="features", values="PR AUC")
    piv = piv.loc[["Logistic regression", "Random forest", "XGBoost"]]
    rules = res[res.features == "rule"].set_index("model")["PR AUC"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(piv))
    w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, piv["with state"], w, color="#257de0", label="with state features")
    b2 = ax.bar(x + w / 2 + 0.01, piv["no state"], w, color="#9cc3ef", label="without state features")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                    ha="center", fontsize=10, color=TEXT)
    ax.axhline(rules.max(), color="#7a7a7a", ls=(0, (5, 3)), lw=1.5,
               label=f"best rule baseline ({rules.max():.3f})")
    ax.set_xticks(x, piv.index)
    ax.set_ylabel("Test-year PR AUC")
    ax.set_title("Do models still win without state?")
    ax.set_ylim(0, max(piv.max().max(), rules.max()) * 1.45)
    ax.legend(loc="upper left", fontsize=10, ncol=1)
    ax.grid(axis="x", visible=False)
    _save(fig, "state_ablation.png")


def rules_failed_bar(by_fail):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = [("0 (qualifies)" if i == 0 else (f"{i}+" if i == by_fail.index.max() else str(i)))
              for i in by_fail.index]
    bars = ax.bar(labels, by_fail["mean"] * 100, color="#257de0", width=0.65)
    for b, n in zip(bars, by_fail["size"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                f"{b.get_height():.1f}%\n(n={n:,})", ha="center", fontsize=9.5, color=TEXT)
    ax.set_xlabel("Number of approximate CMS rules failed")
    ax.set_ylabel("Homes with IJ in next 12 months (%)")
    ax.set_title("IJ rate by CMS rules failed")
    ax.set_ylim(0, by_fail["mean"].max() * 100 * 1.3)
    ax.grid(axis="x", visible=False)
    _save(fig, "rules_failed.png")


PRETTY = {
    "n_ij_24m": "IJ citations, past 24 mo", "n_ij_12m": "IJ citations, past 12 mo",
    "health_score": "Weighted health inspection score", "n_complaint_cit_24m": "Complaint citations, 24 mo",
    "n_complaint_cit_12m": "Complaint citations, 12 mo", "chain_ij_rate_12m": "Chain IJ rate (other homes)",
    "state_ij_rate_12m": "State IJ rate, past 12 mo", "months_since_std_survey": "Months since standard survey",
    "beds": "Certified beds", "n_cit_24m": "All citations, 24 mo", "n_cit_12m": "All citations, 12 mo",
    "n_harm_24m": "Harm (G-I) citations, 24 mo", "n_harm_12m": "Harm (G-I) citations, 12 mo",
    "n_abuse_24m": "Abuse citations, 24 mo", "n_abuse_12m": "Abuse citations, 12 mo",
    "log_fine_amt_18m": "Fines, 18 mo (log $)", "n_fines_18m": "Number of fines, 18 mo",
    "n_complaint_surveys_24m": "Complaint surveys, 24 mo", "n_complaint_surveys_12m": "Complaint surveys, 12 mo",
    "max_points_24m": "Worst citation severity, 24 mo", "years_since_last_ij": "Years since last IJ",
    "n_ij_surveys_24m": "Surveys with IJ, 24 mo", "n_ij_complaint_24m": "IJ from complaints, 24 mo",
    "points_last_std": "Points on last standard survey", "n_def_last_std": "Citations on last standard survey",
    "facility_age_years": "Years since certification", "chain_size": "Chain size",
    "n_owners": "Number of owners", "n_org_owners": "Organization owners", "own_forprofit": "For-profit",
    "n_sqc_24m": "SQC-type citations, 24 mo", "n_sqc_12m": "SQC-type citations, 12 mo",
    "n_std_surveys_24m": "Standard surveys, 24 mo", "urban": "Urban", "owner_change_12m": "New owner, 12 mo",
    "STATE": "State (one-hot, all states)", "n_denials_18m": "Payment denials, 18 mo",
    "no_ij_24m": "No IJ in 24 mo", "overdue_15m": "Standard survey overdue (>15 mo)",
}


def shap_summary(pipe, X, top=12):
    import shap
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X)
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names)
    group = ["STATE" if n.startswith("state_") and n != "state_ij_rate_12m" else n for n in names]
    imp = imp.groupby(group).sum().sort_values(ascending=False)
    # one SHAP value per home for the grouped state variable: sum the one-hots
    d = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.barh([PRETTY.get(n, n) for n in d.index], d.values, color="#257de0", height=0.62)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("What drives XGBoost risk scores")
    ax.grid(axis="y", visible=False)
    _save(fig, "shap_importance.png")
    # direction: correlation between feature value and its SHAP value
    direction = {}
    for i, n in enumerate(names):
        if np.std(Xt[:, i]) > 0:
            direction[n] = np.corrcoef(Xt[:, i], sv[:, i])[0, 1]
    out = pd.DataFrame({"mean_abs_shap": imp})
    out["direction_corr"] = pd.Series(direction)
    return out

"""Model definitions, hyperparameter grids, and evaluation metrics."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import RANDOM_STATE

NON_FEATURES = ["y", "inspected"]
STATE_FEATURES = ["state", "state_ij_rate_12m"]


def feature_columns(df, use_state=True, extra=()):
    cols = [c for c in df.columns if c not in NON_FEATURES and c not in extra]
    if not use_state:
        cols = [c for c in cols if c not in STATE_FEATURES]
    return cols + list(extra)


def _preprocessor(X, log_numeric):
    """Median imputation for numbers, one-hot for state.

    For logistic regression we also apply log1p to the skewed, non-negative
    numeric columns and standardize, so that coefficients are comparable.
    """
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log_numeric:
        skewed = [i for i, c in enumerate(num) if (X[c].min() >= 0) and (X[c].skew() > 2)]
        steps.append(("log", ColumnTransformer(
            [("log1p", FunctionTransformer(np.log1p), skewed)], remainder="passthrough")))
        steps.append(("scale", StandardScaler()))
    trans = [("num", Pipeline(steps), num)]
    if cat:
        trans.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat))
    return ColumnTransformer(trans)


def make_models(X, y):
    """Return {name: (pipeline, param_grid)}. Grids are kept small for a laptop."""
    pos_weight = float((y == 0).sum() / (y == 1).sum())
    lr = Pipeline([("prep", _preprocessor(X, log_numeric=True)),
                   ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))])
    rf = Pipeline([("prep", _preprocessor(X, log_numeric=False)),
                   ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                  n_jobs=-1, random_state=RANDOM_STATE))])
    xgb = Pipeline([("prep", _preprocessor(X, log_numeric=False)),
                    ("clf", XGBClassifier(tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                                          eval_metric="aucpr", n_jobs=-1, random_state=RANDOM_STATE))])
    return {
        "Logistic regression": (lr, {"clf__C": [0.001, 0.01, 0.1, 1.0]}),
        "Random forest": (rf, {"clf__max_depth": [16, None],
                               "clf__min_samples_leaf": [5, 20, 50],
                               "clf__max_features": ["sqrt", 0.3, 0.5]}),
        "XGBoost": (xgb, {"clf__n_estimators": [150, 300, 600],
                          "clf__max_depth": [2, 3, 4],
                          "clf__learning_rate": [0.01, 0.03, 0.1],
                          "clf__scale_pos_weight": [1.0, round(pos_weight, 2)]}),
    }


def tune(pipe, grid, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
    gs.fit(X, y)
    return gs


# ---------------------------------------------------------------- metrics
def precision_at_k(y, score, frac=0.10):
    y = np.asarray(y)
    k = int(round(len(y) * frac))
    order = np.argsort(-np.asarray(score), kind="stable")
    return y[order[:k]].mean()


def recall_at_k(y, score, frac=0.10):
    y = np.asarray(y)
    k = int(round(len(y) * frac))
    order = np.argsort(-np.asarray(score), kind="stable")
    return y[order[:k]].sum() / y.sum()


def metrics(y, score):
    return {"PR AUC": average_precision_score(y, score),
            "ROC AUC": roc_auc_score(y, score),
            "Precision@10%": precision_at_k(y, score),
            "Recall@10%": recall_at_k(y, score)}


def bootstrap_ap_diff(y, s_model, s_rule, n=1000, seed=RANDOM_STATE):
    """95% bootstrap CI for PR AUC(model) - PR AUC(rule), resampling homes."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y, s_model, s_rule))
    diffs, aps = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        ap_a = average_precision_score(y[i], a[i])
        diffs.append(ap_a - average_precision_score(y[i], b[i]))
        aps.append(ap_a)
    return (np.percentile(aps, [2.5, 97.5]), np.percentile(diffs, [2.5, 97.5]))

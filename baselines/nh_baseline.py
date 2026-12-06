"""Nursing home immediate-jeopardy (IJ) prediction baseline.
Features: Dec 2025 snapshot (released Jan 14, 2026).
Label: any J/K/L health citation with survey date after the snapshot cutoff,
taken from the Oct 2026 Health Citations file.
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

D = sys.argv[1]
J, C = D + '/nh_annual/jan/', D + '/nh_current/'
rd = lambda f, **k: pd.read_csv(f, low_memory=False, encoding='latin1', **k)
CCN = 'CMS Certification Number (CCN)'
IJ = {'J', 'K', 'L'}
HARM = {'G', 'H', 'I', 'J', 'K', 'L'}

# ---- label window
h_old = rd(J + 'NH_HealthCitations_Dec2025.csv')
h_old['Survey Date'] = pd.to_datetime(h_old['Survey Date'])
cutoff = h_old['Survey Date'].max()
h_new = rd(C + 'r5ix-sfxw_2026-10-01_NH_HealthCitations_Oct2026.csv')
h_new['Survey Date'] = pd.to_datetime(h_new['Survey Date'])
win = h_new[h_new['Survey Date'] > cutoff]
label_ccn = set(win.loc[win['Scope Severity Code'].isin(IJ), CCN])
sd = rd(C + 'svdt-c123_2026-10-01_NH_SurveyDates_Oct2026.csv')
sd_col = [c for c in sd.columns if 'date' in c.lower()][0]
sd[sd_col] = pd.to_datetime(sd[sd_col])
surveyed_ccn = set(sd.loc[sd[sd_col] > cutoff, CCN])

# ---- features
p = rd(J + 'NH_ProviderInfo_Dec2025.csv')
num = p.select_dtypes('number').columns.drop(['Latitude', 'Longitude', 'Provider SSA County Code', 'ZIP Code'], errors='ignore')
num = [c for c in num if 'Footnote' not in c and 'footnote' not in c]
cat = ['State', 'Ownership Type', 'Provider Type', 'Urban', 'Special Focus Status', 'Abuse Icon',
       'Provider Changed Ownership in Last 12 Months', 'Provider Resides in Hospital',
       'Continuing Care Retirement Community', 'With a Resident and Family Council']
X = p[[CCN] + num + cat].copy()
X['in_chain'] = p['Chain ID'].notna().astype(int)

g = h_old.groupby(CCN)
hist = pd.DataFrame({
    'past_ij': g['Scope Severity Code'].apply(lambda s: s.isin(IJ).sum()),
    'past_harm': g['Scope Severity Code'].apply(lambda s: s.isin(HARM).sum()),
    'past_defs': g.size(),
    'past_complaint': g['Complaint Deficiency'].apply(lambda s: (s.astype(str).str.upper().str.startswith('Y') | (s.astype(str) == 'True')).sum()),
    'days_since_survey': (cutoff - g['Survey Date'].max()).dt.days,
}).reset_index()
pen = rd(J + 'NH_Penalties_Dec2025.csv')
pen = pen.groupby(CCN).agg(pen_n=('Penalty Type', 'size'), pen_fine=('Fine Amount', 'sum')).reset_index()
own = rd(J + 'NH_Ownership_Dec2025.csv')
own = own.groupby(CCN).agg(n_owner_rows=('Owner Name', 'size'), n_owners=('Owner Name', 'nunique')).reset_index()
for t in (hist, pen, own):
    X = X.merge(t, on=CCN, how='left')
for c in ['past_ij', 'past_harm', 'past_defs', 'past_complaint', 'pen_n', 'pen_fine']:
    X[c] = X[c].fillna(0)
y = X[CCN].isin(label_ccn).astype(int).values

feats_num = [c for c in X.columns if c not in cat + [CCN]]
for c in cat:
    X[c] = X[c].astype(str)

pre = ColumnTransformer([
    ('n', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), feats_num),
    ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=20), cat)])
Xtr, Xte, ytr, yte, ctr, cte = train_test_split(X, y, X[CCN], test_size=0.2, stratify=y, random_state=42)
models = {
    'LogReg': LogisticRegression(max_iter=3000, C=0.5, class_weight='balanced'),
    'RandomForest': RandomForestClassifier(400, min_samples_leaf=5, n_jobs=-1, class_weight='balanced_subsample', random_state=42),
    'HistGB': HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42),
}
res = {'cutoff': str(cutoff.date()), 'label_window_max': str(win['Survey Date'].max().date()),
       'n_facilities': int(len(X)), 'n_features_raw': int(len(feats_num) + len(cat)),
       'positive_rate': round(float(y.mean()), 4),
       'surveyed_in_window': int(X[CCN].isin(surveyed_ccn).sum()),
       'positive_rate_among_surveyed': round(float(y[X[CCN].isin(surveyed_ccn)].mean()), 4)}
rule = (Xte['past_ij'] > 0).astype(int)
res['rule_past_ij'] = {'AUC': round(roc_auc_score(yte, Xte['past_ij']), 3), 'PR_AUC': round(average_precision_score(yte, Xte['past_ij']), 3)}
for n, m in models.items():
    pipe = make_pipeline(pre, m).fit(Xtr, ytr)
    pr = pipe.predict_proba(Xte)[:, 1]
    k = int(0.1 * len(pr)); top = np.argsort(-pr)[:k]
    res[n] = {'AUC': round(roc_auc_score(yte, pr), 3), 'PR_AUC': round(average_precision_score(yte, pr), 3),
              'precision_top10pct': round(float(yte[top].mean()), 3)}
    if n == 'HistGB':
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(pipe, Xte, yte, scoring='roc_auc', n_repeats=5, random_state=0, n_jobs=-1)
        res['top_features'] = list(pd.Series(pi.importances_mean, index=Xte.columns).sort_values(ascending=False).head(10).round(4).items())
print(json.dumps(res, indent=1, default=str))

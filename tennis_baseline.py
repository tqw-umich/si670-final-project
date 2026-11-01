"""Tennis net-approach baseline (Match Charting Project).
Unit = point. Parse the raw shot string ourselves (the convenience columns
like 1stSV are NOT in the public points files).
Task A: server serve-and-volleys on this point (decided at the serve).
Task B: either player comes to the net at any time in the point.
"""
import sys, re, glob, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

T = sys.argv[1]
SHOT = set('fbrsvzopuylmhijktq')          # rally shot-type letters
NETSHOT = set('vzopuyhijk')                # volleys / half-volleys / overheads
FAULT = re.compile(r'^c*[0456]?[nwdxge!V]')  # serve fault codes

rows = []
for g in ('m', 'w'):
    pts = pd.concat([pd.read_csv(f, low_memory=False, encoding='latin1', dtype=str)
                     for f in glob.glob(f'{T}/charting-{g}-points*.csv')])
    pts['gender'] = g
    rows.append(pts)
pts = pd.concat(rows, ignore_index=True)
mt = pd.concat([pd.read_csv(f'{T}/charting-{g}-matches.csv', encoding='latin1', dtype=str) for g in 'mw'])
n_raw = len(pts)

def parse(row):
    s1, s2 = str(row['1st']), row['2nd']
    second = isinstance(s2, str) and s2.strip() != '' and s2 != 'nan'
    s = s2 if second else s1
    if not isinstance(s, str) or s == 'nan' or not re.match(r'^c*[0456]', s):
        return None
    # split into serve + rally shots
    toks, cur = [], ''
    for ch in s:
        if ch in SHOT and cur:
            toks.append(cur); cur = ch
        else:
            cur += ch
    toks.append(cur)
    serve = toks[0]
    snv = '+' in serve
    srv_net = snv or any(('+' in t or '-' in t or t[0] in NETSHOT) for t in toks[2::2])
    ret_net = any(('+' in t or '-' in t or t[0] in NETSHOT) for t in toks[1::2])
    dirc = re.match(r'^c*([0456])', serve).group(1)
    return (int(second), dirc, int(snv), int(srv_net or ret_net), int(srv_net), len(toks))

parsed = pts.apply(parse, axis=1)
ok = parsed.notna()
P = pts[ok].copy()
P[['serve2', 'serve_dir', 'y_snv', 'y_any_net', 'y_srv_net', 'n_shots']] = pd.DataFrame(parsed[ok].tolist(), index=P.index)
P = P.merge(mt[['match_id', 'Player 1', 'Player 2', 'Pl 1 hand', 'Pl 2 hand', 'Date', 'Surface', 'Round', 'Best of']], on='match_id', how='left')
for c in ['Set1', 'Set2', 'Gm1', 'Gm2', 'Pt']:
    P[c] = pd.to_numeric(P[c], errors='coerce')
srv1 = P['Svr'] == '1'
P['server'] = np.where(srv1, P['Player 1'], P['Player 2'])
P['returner'] = np.where(srv1, P['Player 2'], P['Player 1'])
P['srv_hand'] = np.where(srv1, P['Pl 1 hand'], P['Pl 2 hand'])
P['ret_hand'] = np.where(srv1, P['Pl 2 hand'], P['Pl 1 hand'])
P['srv_sets'] = np.where(srv1, P['Set1'], P['Set2']); P['ret_sets'] = np.where(srv1, P['Set2'], P['Set1'])
P['srv_games'] = np.where(srv1, P['Gm1'], P['Gm2']); P['ret_games'] = np.where(srv1, P['Gm2'], P['Gm1'])
sc = P['Pts'].astype(str).str.split('-', expand=True)
tomap = {'0': 0, '15': 1, '30': 2, '40': 3, 'AD': 4}
a = pd.to_numeric(sc[0].map(tomap).fillna(sc[0]), errors='coerce'); b = pd.to_numeric(sc[1].map(tomap).fillna(sc[1]), errors='coerce')
P['srv_pts'], P['ret_pts'] = a, b      # Pts is written from the server's view
P['break_pt'] = ((b >= 3) & (b > a) & (P['Gm1'] + P['Gm2'] < 12)).astype(int)
P['year'] = pd.to_numeric(P['Date'].str[:4], errors='coerce')

gss = GroupShuffleSplit(1, test_size=0.2, random_state=42)
tr, te = next(gss.split(P, groups=P['match_id']))
Ptr, Pte = P.iloc[tr].copy(), P.iloc[te].copy()

res = {'raw_points': int(n_raw), 'parsed_points': int(len(P)), 'parse_rate': round(len(P) / n_raw, 4),
       'matches': int(P['match_id'].nunique()), 'players': int(pd.concat([P['server'], P['returner']]).nunique())}
num = ['srv_sets', 'ret_sets', 'srv_games', 'ret_games', 'srv_pts', 'ret_pts', 'break_pt', 'serve2', 'year', 'Pt']
cat = ['gender', 'Surface', 'Round', 'Best of', 'srv_hand', 'ret_hand', 'serve_dir']

for task in ['y_snv', 'y_srv_net', 'y_any_net']:
    tr_, te_ = Ptr.copy(), Pte.copy()
    # player tendency, learned from training matches only (smoothed)
    gm = tr_[task].mean()
    for who in ['server', 'returner']:
        st = tr_.groupby(who)[task].agg(['sum', 'count'])
        enc = (st['sum'] + 50 * gm) / (st['count'] + 50)
        tr_[who + '_rate'] = tr_[who].map(enc); te_[who + '_rate'] = te_[who].map(enc).fillna(gm)
    feats_n = num + ['server_rate', 'returner_rate']
    f_cat = cat if task != 'y_snv' else cat  # serve direction is chosen together with the serve
    pre = ColumnTransformer([('n', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), feats_n),
                             ('c', OneHotEncoder(handle_unknown='ignore', min_frequency=50, sparse_output=False), f_cat)])
    out = {'positive_rate': round(float(P[task].mean()), 4)}
    for name, m in [('LogReg', LogisticRegression(max_iter=2000, class_weight='balanced')),
                    ('HistGB', HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=42))]:
        Xtr = tr_[feats_n + f_cat].astype({c: str for c in f_cat})
        Xte = te_[feats_n + f_cat].astype({c: str for c in f_cat})
        pipe = make_pipeline(pre, m).fit(Xtr, tr_[task])
        pr = pipe.predict_proba(Xte)[:, 1]
        out[name] = {'AUC': round(roc_auc_score(te_[task], pr), 3), 'PR_AUC': round(average_precision_score(te_[task], pr), 3)}
    out['player_rate_only_AUC'] = round(roc_auc_score(te_[task], te_['server_rate'] + te_['returner_rate']), 3)
    res[task] = out
# quick sanity: S&V rate by surface
res['snv_by_surface'] = P.groupby('Surface')['y_snv'].mean().round(4).to_dict()
print(json.dumps(res, indent=1, default=str))

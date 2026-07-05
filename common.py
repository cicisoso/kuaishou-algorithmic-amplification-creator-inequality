"""Shared core for the amplification-audit experiments (R001-R016).

Implements the frozen protocol in refine-logs/FINAL_PROPOSAL.md:
- sample rule: NORMAL videos, n_random >= threshold, NO exposure filter (e=0 retained)
- primary exposure measure: same-period standard log impression counts
- q-hat: beta-binomial empirical-Bayes shrinkage (method of moments)
- two-tier audit statistics + author-cluster bootstrap
"""
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
# Dataset root: set KUAI_DATA to override; defaults to ../datasets next to this repo
BASE = Path(os.environ.get('KUAI_DATA', Path(__file__).resolve().parent.parent / 'datasets'))
PURE = BASE / 'KuaiRand/KuaiRand-Pure/data'
RESULTS = Path(__file__).resolve().parent / 'results'
METRICS = ['click', 'long_view', 'like']

LOG_COLS = ['user_id', 'video_id', 'is_click', 'is_like', 'is_hate', 'long_view', 'play_time_ms']


def load_pure_logs():
    rnd = pd.read_csv(PURE / 'log_random_4_22_to_5_08_pure.csv', usecols=LOG_COLS)
    std_same = pd.read_csv(PURE / 'log_standard_4_22_to_5_08_pure.csv', usecols=['user_id', 'video_id'])
    std_pre = pd.read_csv(PURE / 'log_standard_4_08_to_4_21_pure.csv', usecols=['user_id', 'video_id'])
    vb = pd.read_csv(PURE / 'video_features_basic_pure.csv',
                     usecols=['video_id', 'author_id', 'video_type', 'video_duration', 'tag'])
    vs = pd.read_csv(PURE / 'video_features_statistic_pure.csv', usecols=['video_id', 'show_cnt'])
    return rnd, std_same, std_pre, vb, vs


def eb_shrink(y, n, floor_M=5.0, cap_M=2000.0):
    """Beta-binomial EB shrinkage via method of moments. y,n: arrays per video."""
    y, n = np.asarray(y, float), np.asarray(n, float)
    p = y / n
    m = y.sum() / n.sum()
    samp_var = float((m * (1 - m) / n).mean())
    tau2 = max(float(np.var(p, ddof=1)) - samp_var, 1e-8)
    M = float(np.clip(m * (1 - m) / tau2 - 1, floor_M, cap_M))
    alpha, beta = m * M, (1 - m) * M
    return (y + alpha) / (n + alpha + beta), {'pool_mean': m, 'prior_strength': M, 'tau2': tau2}


def build_video_table(min_n=50):
    """Video-level analysis table. e=0 videos RETAINED (Round-2 action item #2)."""
    rnd, std_same, std_pre, vb, vs = load_pure_logs()
    rnd = rnd.rename(columns={'is_click': 'click', 'is_like': 'like'})
    agg = rnd.groupby('video_id').agg(
        n=('click', 'size'), y_click=('click', 'sum'),
        y_long_view=('long_view', 'sum'), y_like=('like', 'sum'))
    e1 = std_same.groupby('video_id').size().rename('e_main')
    e0 = std_pre.groupby('video_id').size().rename('e_pre')
    v = (vb.merge(agg, on='video_id', how='inner')
           .merge(vs, on='video_id', how='left')
           .join(e1, on='video_id').join(e0, on='video_id'))
    v[['e_main', 'e_pre']] = v[['e_main', 'e_pre']].fillna(0)
    v['e_show'] = v['show_cnt'].fillna(0)
    v = v[(v.video_type == 'NORMAL') & (v.n >= min_n)].copy()
    priors = {}
    for m in METRICS:
        v[f'q_{m}'], priors[m] = eb_shrink(v[f'y_{m}'].values, v.n.values)
    # composite = mean of percentile ranks of the three shrunken metrics
    v['q_composite'] = np.mean([v[f'q_{m}'].rank(pct=True).values for m in METRICS], axis=0)
    v['tag1'] = v.tag.astype(str).str.split(',').str[0]
    v['dur_q'] = pd.qcut(v.video_duration.rank(method='first'), 5, labels=False)
    return v.reset_index(drop=True), priors


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    s = x.sum()
    if n == 0 or s <= 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * s))


def ols(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    return beta, float(r2), resid


def fe_dummies(v, cols=('tag1', 'dur_q')):
    dums = [pd.get_dummies(v[c], prefix=c, drop_first=True, dtype=float) for c in cols]
    return np.column_stack([np.ones(len(v))] + [d.values for d in dums])


def within_fe_r2(y, x, v):
    """Partial R^2 of x after residualizing both on FE dummies."""
    D = fe_dummies(v)
    _, _, ry = ols(y, D)
    _, _, rx = ols(x, D)
    b, *_ = np.linalg.lstsq(rx.reshape(-1, 1), ry, rcond=None)
    r2 = 1 - (ry - rx * b[0]).var() / ry.var()
    return float(b[0]), float(r2)


def ppml(y, X, iters=100, tol=1e-9):
    """Poisson pseudo-ML (handles e=0 outcomes natively)."""
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 1e-9))
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        z = eta + (y - mu) / np.maximum(mu, 1e-12)
        XtW = X.T * mu
        new = np.linalg.solve(XtW @ X + 1e-9 * np.eye(X.shape[1]), XtW @ z)
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    return beta


def author_table(v, q_col='q_click', e_col='e_main', gamma=1.0, agg='portfolio'):
    """Author-level actual exposure vs appeal-proportional benchmark.
    agg='portfolio': author benchmark mass = sum_v q^gamma (main, Round-2 item #1)
    agg='mean'     : author benchmark mass = pooled (sum_v y / sum_v n)^gamma (robustness)
    """
    w = v.copy()
    w['bmass'] = w[q_col] ** gamma
    a = w.groupby('author_id').agg(e=(e_col, 'sum'), bmass=('bmass', 'sum'), nvid=('video_id', 'count'))
    if agg == 'mean':  # pooled author appeal: sum(y)/sum(n) per frozen proposal
        y_col = 'y_' + q_col.removeprefix('q_')
        if y_col in w.columns:
            a['bmass'] = (w.groupby('author_id')[y_col].sum() /
                          w.groupby('author_id')['n'].sum()) ** gamma
        else:  # composite has no raw counts; fall back to mean of q
            a['bmass'] = w.groupby('author_id')[q_col].mean() ** gamma
    a['e_share'] = a.e / a.e.sum()
    a['b_share'] = a.bmass / a.bmass.sum()
    return a


def ar_topk(a, k=0.10):
    """Excess-concentration ratio: top-k% authors' actual share / benchmark share."""
    s = a.sort_values('e', ascending=False)
    kk = max(1, int(len(s) * k))
    top = s.head(kk)
    return float(top.e_share.sum() / top.b_share.sum()), float(top.e_share.sum()), float(top.b_share.sum())


def excess_gini(a):
    g_act = gini(a.e_share.values)
    g_b = gini(a.b_share.values)
    diff = float(g_act - g_b)
    share = float(diff / g_act) if g_act > 0 else np.nan
    return g_act, g_b, diff, share


def oaxaca(v, q_col='q_click', e_col='e_main', top_frac=0.10, gamma=1.0):
    """AUTHOR-level head-vs-tail gap decomposition (frozen proposal; code-review fix).
    y = log(author exposure + 1), x = log(author portfolio quality mass)."""
    a = author_table(v, q_col=q_col, e_col=e_col, gamma=gamma, agg='portfolio').copy()
    kk = max(1, int(len(a) * top_frac))
    head_ids = set(a.sort_values('e', ascending=False).head(kk).index)
    a['y'] = np.log(a['e'] + 1)
    a['x'] = np.log(a['bmass'])
    h = a.loc[a.index.isin(head_ids)]
    t = a.loc[~a.index.isin(head_ids)]
    gap = h.y.mean() - t.y.mean()
    dx = h.x.mean() - t.x.mean()
    out = {}
    for name, sub in [('pooled', a), ('head', h), ('tail', t)]:
        if gap == 0 or len(sub) < 2 or sub.x.var() == 0:
            out[name] = np.nan
        else:
            b, _, _ = ols(sub.y.values, np.column_stack([np.ones(len(sub)), sub.x.values]))
            out[name] = float(b[1] * dx / gap)
    return {'gap_log_exposure': float(gap), 'explained_share': out, 'dx': float(dx)}


def exposure_tiers(e, n_tiers=10):
    """Zero-exposure videos form their own bottom tier; positives are qcut above it
    (avoids arbitrary tie-splitting of the e=0 mass)."""
    e = pd.Series(np.asarray(e))
    tiers = pd.Series(np.zeros(len(e), dtype=int), index=e.index)
    pos = e > 0
    if pos.sum() > n_tiers:
        tiers[pos] = pd.qcut(e[pos].rank(method='first'), n_tiers - 1, labels=False).astype(int) + 1
    return tiers.values


def wilson_ci(y, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan]
    p = y / n
    den = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return [float(center - half), float(center + half)]


def cluster_bootstrap(v, stat_fn, B=1000, seed=SEED):
    """Author-cluster bootstrap: resample authors with their video portfolios."""
    rng = np.random.default_rng(seed)
    groups = {aid: idx.values for aid, idx in v.groupby('author_id').groups.items()}
    authors = np.array(list(groups.keys()))
    stats = []
    for _ in range(B):
        sample = rng.choice(authors, size=len(authors), replace=True)
        rows = np.concatenate([groups[a] for a in sample])
        vb = v.loc[rows].copy()
        # relabel duplicated authors so each draw is a distinct cluster
        vb['author_id'] = np.repeat(np.arange(len(sample)), [len(groups[a]) for a in sample])
        stats.append(stat_fn(vb))
    arr = np.array(stats, dtype=float)
    return {'mean': float(np.nanmean(arr)),
            'ci95': [float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))]}


class NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(run_id, payload):
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f'{run_id}.json'
    with open(p, 'w') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, cls=NpEncoder)
    print(f'[saved] {p}')

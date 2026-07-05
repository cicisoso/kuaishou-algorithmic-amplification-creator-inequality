"""M0: R001 pipeline rebuild | R002 A1 uniformity | R003 split-half reliability.
Gate: reliability(click) >= 0.5, else escalate to n>=100 sample rule."""
import numpy as np
import pandas as pd
from common import (SEED, PURE, METRICS, load_pure_logs, build_video_table,
                    eb_shrink, save_json)

rng = np.random.default_rng(SEED)

# ---------- R001: pipeline rebuild with e=0 retention ----------
v, priors = build_video_table(min_n=50)
r001 = {
    'videos_analyzed': len(v),
    'authors': int(v.author_id.nunique()),
    'videos_e_main_zero_retained': int((v.e_main == 0).sum()),
    'videos_e_pre_zero': int((v.e_pre == 0).sum()),
    'share_e_main_zero': float((v.e_main == 0).mean()),
    'total_e_main_impressions': int(v.e_main.sum()),
    'q_priors': priors,
    'n_random_stats': {'mean': float(v.n.mean()), 'median': float(v.n.median()),
                       'p5': float(v.n.quantile(.05)), 'min': int(v.n.min())},
}
print('R001', r001)
save_json('R001_pipeline', r001)

# ---------- R002: A1 uniformity of random insertion ----------
rnd, *_ = load_pure_logs()
n_i = rnd.groupby('video_id').size()
lam = n_i.mean()
dispersion = float(n_i.var() / lam)  # Poisson => ~1
cv = float(n_i.std() / lam)
# user-side skew (informational: q-hat is a user-population-weighted appeal estimate)
u_i = rnd.groupby('user_id').size()
r002 = {
    'videos_in_random_log': int(len(n_i)),
    'impressions_per_video': {'mean': float(lam), 'cv': cv, 'min': int(n_i.min()),
                              'p1': float(n_i.quantile(.01)), 'p99': float(n_i.quantile(.99))},
    'poisson_dispersion_index': dispersion,
    'share_videos_below_50': float((n_i < 50).mean()),
    'user_impressions_gini_note': float((u_i.sort_values(ascending=False).head(int(len(u_i)*.1)).sum()) / u_i.sum()),
    'verdict': 'PASS' if cv < 0.5 else 'OVERDISPERSED-REVIEW',
    'note': 'per-video q-hat unbiasedness needs random USER assignment per impression, not equal counts; '
            'count dispersion is informational. IPW fallback only if extreme.',
}
print('R002', r002)
save_json('R002_uniformity', r002)

# ---------- R003: split-half reliability of q-hat ----------
# restricted to the MAIN analysis sample (code-review fix); deterministic
# odd/even halves by within-video impression order
rnd = rnd.rename(columns={'is_click': 'click', 'is_like': 'like'})
rnd = rnd[rnd.video_id.isin(set(v.video_id))].copy()
rnd['half'] = rnd.groupby('video_id').cumcount() % 2
rel = {}
for m in METRICS:
    g = rnd.groupby(['video_id', 'half'])[m].agg(['sum', 'size']).unstack()
    ok = g[('size', 0)].ge(25) & g[('size', 1)].ge(25)
    g = g[ok]
    p0 = g[('sum', 0)] / g[('size', 0)]
    p1 = g[('sum', 1)] / g[('size', 1)]
    r_half = float(np.corrcoef(p0, p1)[0, 1])
    r_sb = 2 * r_half / (1 + r_half)  # Spearman-Brown: reliability at full n
    q0, _ = eb_shrink(g[('sum', 0)].values, g[('size', 0)].values)
    q1, _ = eb_shrink(g[('sum', 1)].values, g[('size', 1)].values)
    r_shrunk = float(np.corrcoef(q0, q1)[0, 1])
    rel[m] = {'r_split_half_raw': r_half, 'r_spearman_brown': float(r_sb),
              'r_split_half_shrunk': r_shrunk, 'videos': int(len(g))}
gate = rel['click']['r_spearman_brown'] >= 0.5
r003 = {'reliability': rel,
        'gate_click_ge_0.5': bool(gate),
        'action': 'proceed with n>=50 sample' if gate else 'ESCALATE to n>=100 rule (plan fallback)'}
print('R003', r003)
save_json('R003_reliability', r003)
print('\nM0 GATE:', 'PASS' if gate else 'ESCALATE')

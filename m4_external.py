"""M4a: R014 exposure-measure parallel (show_cnt / pre-period std log)
     | R015 KuaiRand-1K replication (author exposure shares vs Pure q-hat benchmark)."""
import glob
import numpy as np
import pandas as pd
from common import (BASE, build_video_table, ols, author_table, ar_topk,
                    excess_gini, oaxaca, save_json)

v, _ = build_video_table(min_n=50)

def main_stats(v, e_col):
    a = author_table(v, e_col=e_col)
    ar10 = ar_topk(a, 0.10)[0]
    g_act, g_b, x_diff, xs = excess_gini(a)
    b, r2, _ = ols(np.log(v[e_col].values + 1),
                   np.column_stack([np.ones(len(v)), np.log(v.q_click.values)]))
    oax = oaxaca(v, e_col=e_col)
    return {'AR10': round(ar10, 3), 'gini_actual': round(g_act, 3),
            'excess_diff': round(x_diff, 3), 'excess_share': round(xs, 3),
            'beta': round(float(b[1]), 3),
            'r2': round(r2, 3), 'oaxaca_unexplained_pooled': round(1 - oax['explained_share']['pooled'], 3),
            'zero_e_share': round(float((v[e_col] == 0).mean()), 3)}

# ---------- R014: three exposure measures in parallel ----------
r014 = {'e_main(same-period std log, PRIMARY)': main_stats(v, 'e_main'),
        'e_show(platform show_cnt)': main_stats(v, 'e_show'),
        'e_pre(pre-period std log)': main_stats(v, 'e_pre')}
print('R014', r014)
save_json('R014_exposure_measures', r014)

# ---------- R015: KuaiRand-1K replication ----------
d1k = BASE / 'KuaiRand/KuaiRand-1K/data'
files = sorted(glob.glob(str(d1k / 'log_standard_4_22_to_5_08_1k*.csv')))
pool = set(v.video_id)
counts = {}
users = set()
for f in files:
    for chunk in pd.read_csv(f, usecols=['user_id', 'video_id'], chunksize=2_000_000):
        users.update(chunk.user_id.unique().tolist())
        c = chunk[chunk.video_id.isin(pool)].video_id.value_counts()
        for vid, n in c.items():
            counts[vid] = counts.get(vid, 0) + int(n)
e1k = pd.Series(counts, name='e_1k')
v1 = v.merge(e1k, left_on='video_id', right_index=True, how='left')
v1['e_1k'] = v1['e_1k'].fillna(0)
cov = float((v1.e_1k > 0).mean())
if (v1.e_1k > 0).sum() > 100:
    stats_1k = main_stats(v1, 'e_1k')
else:
    stats_1k = {'error': 'insufficient pool coverage in 1K logs'}
r015 = {'files': [f.split('/')[-1] for f in files], 'users_1k': len(users),
        'pool_videos_covered_share': cov,
        'pool_impressions_in_1k': int(v1.e_1k.sum()),
        'replication(same-period std log of 1K users)': stats_1k,
        'note': 'direction check: independent user sample (1,000 users), Pure q-hat benchmark'}
print('R015', r015)
save_json('R015_1k_replication', r015)

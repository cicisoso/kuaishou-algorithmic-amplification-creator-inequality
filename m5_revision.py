"""M5 (IP&M revision): three supplementary analyses requested in editorial screening.

R017  Temporal-split robustness: recompute appeal and exposure separately on the
      first (22-29 Apr) and second (30 Apr - 8 May) halves of the intervention
      window; report cross-half appeal stability and per-half audit statistics.
R018  Heterogeneity of excess concentration across content categories (tags with
      >= 200 main-sample videos) and video-duration quintiles.
R019  Appeal stability across user-activity strata (top-decile vs remaining
      users) and the portfolio-size incidence of the benchmark shortfall.

Protocol unchanged from the frozen proposal: NORMAL videos, EB-shrunken click
appeal, creator-level portfolio aggregation, gamma=1 benchmark, e=0 retained,
seed 42 everywhere. pandas/numpy only.
"""
import numpy as np
import pandas as pd
from common import (PURE, eb_shrink, ols, author_table, ar_topk, excess_gini,
                    build_video_table, cluster_bootstrap, save_json)

HALF_CUT = 20220429  # last day of the first half (8 days; second half has 9)

print('loading logs...')
rnd = pd.read_csv(PURE / 'log_random_4_22_to_5_08_pure.csv',
                  usecols=['user_id', 'video_id', 'date', 'is_click'])
std = pd.read_csv(PURE / 'log_standard_4_22_to_5_08_pure.csv',
                  usecols=['user_id', 'video_id', 'date'])
v_full, _ = build_video_table(min_n=50)          # canonical main sample (7,260)
main = v_full.set_index('video_id')
main_ids = set(main.index)


def qhat_series(sub, min_n):
    """EB-shrunken click rate per video for a subset of random impressions."""
    g = sub.groupby('video_id')['is_click'].agg(n='size', y='sum')
    g = g[g.n >= min_n]
    if len(g) < 50:
        return pd.Series(dtype=float)
    q, _ = eb_shrink(g.y.values, g.n.values)
    return pd.Series(q, index=g.index, name='q')


def audit(df):
    """Creator-level AR(10) and excess-Gini share for a video table with
    columns author_id / q_click / e_main (protocol aggregation)."""
    a = author_table(df)
    ar10, top_share, bench_share = ar_topk(a, 0.10)
    g_act, g_b, diff, ex_share = excess_gini(a)
    return {'n_videos': int(len(df)), 'n_creators': int(a.shape[0]),
            'AR10': round(ar10, 3), 'top10_share': round(top_share, 4),
            'bench10_share': round(bench_share, 4),
            'gini_actual': round(g_act, 4), 'gini_benchmark': round(g_b, 4),
            'excess_gini_share': round(ex_share, 4)}


# ================= R017: temporal-split robustness =================
print('R017 temporal split...')
r17 = {'design': 'first half 22-29 Apr (8 days) vs second half 30 Apr-8 May (9 days); '
                 'appeal re-estimated per half (min 25 random impressions per half), '
                 'exposure = same-half standard-log impressions; main-sample videos only'}
halves = {}
for name, rsub, ssub in [
        ('half1', rnd[rnd.date <= HALF_CUT], std[std.date <= HALF_CUT]),
        ('half2', rnd[rnd.date > HALF_CUT], std[std.date > HALF_CUT])]:
    q = qhat_series(rsub, min_n=25)
    q = q[q.index.isin(main_ids)]
    e = ssub.groupby('video_id').size().rename('e')
    df = pd.DataFrame({'q_click': q}).join(e, how='left').fillna({'e': 0})
    df['e_main'] = df.pop('e')
    df['author_id'] = main.loc[df.index, 'author_id'].values
    df['video_id'] = df.index
    halves[name] = df
    stats = audit(df)
    boot = cluster_bootstrap(df.reset_index(drop=True),
                             lambda w: ar_topk(author_table(w), 0.10)[0], B=1000)
    stats['AR10_ci95'] = [round(x, 3) for x in boot['ci95']]
    b, r2, _ = ols(np.log(df.e_main.values + 1),
                   np.column_stack([np.ones(len(df)), np.log(df.q_click.values)]))
    stats['ols_elasticity'] = round(float(b[1]), 3)
    stats['ols_r2'] = round(float(r2), 4)
    stats['n_random_impressions'] = int(len(rsub))
    stats['n_std_impressions'] = int(len(ssub))
    r17[name] = stats

common_ids = halves['half1'].index.intersection(halves['half2'].index)
r17['n_videos_in_both_halves'] = int(len(common_ids))
r17['appeal_cross_half_spearman'] = round(float(
    halves['half1'].loc[common_ids, 'q_click']
    .corr(halves['half2'].loc[common_ids, 'q_click'], method='spearman')), 4)
r17['exposure_cross_half_spearman'] = round(float(
    halves['half1'].loc[common_ids, 'e_main']
    .corr(halves['half2'].loc[common_ids, 'e_main'], method='spearman')), 4)
save_json('R017_temporal_split', r17)

# ================= R018: heterogeneity of excess concentration =================
print('R018 heterogeneity...')
r18 = {'design': 'within-group audit statistics; groups = content categories (first tag, '
                 '>=200 main-sample videos) and duration quintiles; gamma=1; '
                 'exploratory heterogeneity, no per-cell bootstrap'}
vv = v_full[['video_id', 'author_id', 'q_click', 'e_main', 'tag1', 'dur_q',
             'video_duration']].copy()
cats = []
for tag, grp in vv.groupby('tag1'):
    if len(grp) >= 200:
        s = audit(grp)
        b, r2, _ = ols(np.log(grp.e_main.values + 1),
                       np.column_stack([np.ones(len(grp)), np.log(grp.q_click.values)]))
        s.update({'tag': str(tag), 'ols_r2': round(float(r2), 4)})
        cats.append(s)
cats.sort(key=lambda s: -s['AR10'])
r18['by_category'] = cats
r18['category_AR10_range'] = [cats[-1]['AR10'], cats[0]['AR10']]
durs = []
for q_, grp in vv.groupby('dur_q'):
    s = audit(grp)
    s.update({'duration_quintile': int(q_) + 1,
              'median_duration_s': round(float(grp.video_duration.median()) / 1000, 1)})
    durs.append(s)
r18['by_duration_quintile'] = durs
r18['duration_AR10_range'] = [min(d['AR10'] for d in durs), max(d['AR10'] for d in durs)]
save_json('R018_heterogeneity', r18)

# ================= R019: user strata + portfolio incidence =================
print('R019 user strata & portfolio...')
user_n = rnd.groupby('user_id').size()
cut = user_n.quantile(0.9)
heavy_users = set(user_n[user_n >= cut].index)
r19 = {'design': 'appeal re-estimated separately from top-decile-activity users vs the '
                 'remaining 90% (min 20 random impressions per video per stratum); '
                 'portfolio incidence: creator benchmark shortfall by portfolio size'}
r19['heavy_user_share_of_impressions'] = round(float(
    rnd.user_id.isin(heavy_users).mean()), 4)
q_heavy = qhat_series(rnd[rnd.user_id.isin(heavy_users)], min_n=20)
q_rest = qhat_series(rnd[~rnd.user_id.isin(heavy_users)], min_n=20)
both = q_heavy.index.intersection(q_rest.index).intersection(main_ids)
r19['n_videos_both_strata'] = int(len(both))
r19['appeal_cross_strata_spearman'] = round(float(
    q_heavy.loc[both].corr(q_rest.loc[both], method='spearman')), 4)

a = author_table(v_full)
a['portfolio_bin'] = pd.cut(a.nvid, bins=[0, 1, 4, np.inf],
                            labels=['1 video', '2-4 videos', '5+ videos'])
port = []
for b_, grp in a.groupby('portfolio_bin', observed=True):
    port.append({'bin': str(b_), 'n_creators': int(len(grp)),
                 'share_below_benchmark': round(float((grp.e_share < grp.b_share).mean()), 4),
                 'median_ratio_actual_to_benchmark': round(float(
                     (grp.e_share / grp.b_share).median()), 4),
                 'share_of_actual_exposure': round(float(grp.e_share.sum()), 4),
                 'share_of_benchmark': round(float(grp.b_share.sum()), 4)})
r19['portfolio_incidence'] = port
single = v_full[v_full.author_id.isin(a.index[a.nvid == 1])]
r19['single_video_creators_audit'] = audit(
    single[['video_id', 'author_id', 'q_click', 'e_main']])
save_json('R019_user_strata_portfolio', r19)
print('M5 DONE')

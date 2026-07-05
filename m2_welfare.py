"""M2b: R012 welfare-justification test — negative feedback on RANDOM impressions
across exposure tiers (tiers by primary measure; e=0 videos form their own bottom tier).
Includes Wilson CIs per tier and an author-level aggregation with author-cluster CI
(code-review fixes)."""
import numpy as np
import pandas as pd
from common import (SEED, load_pure_logs, build_video_table, exposure_tiers,
                    wilson_ci, save_json)

rng = np.random.default_rng(SEED)
v, _ = build_video_table(min_n=50)
rnd, *_ = load_pure_logs()
rnd = rnd.rename(columns={'is_click': 'click', 'is_like': 'like'})
rnd['short_play'] = (rnd.play_time_ms < 3000).astype(int)

v['exp_dec'] = exposure_tiers(v.e_main.values, 10)
r = rnd.merge(v[['video_id', 'exp_dec', 'author_id']], on='video_id', how='inner')

tab = r.groupby('exp_dec').agg(n=('is_hate', 'size'), hate_y=('is_hate', 'sum'),
                               sp_y=('short_play', 'sum'),
                               click=('click', 'mean'), long_view=('long_view', 'mean'))
tab['hate'] = tab.hate_y / tab.n
tab['short_play'] = tab.sp_y / tab.n
tab['hate_wilson_ci'] = [wilson_ci(y, n) for y, n in zip(tab.hate_y, tab.n)]
tab['sp_wilson_ci'] = [wilson_ci(y, n) for y, n in zip(tab.sp_y, tab.n)]

lo, hi = r[r.exp_dec <= 4], r[r.exp_dec >= 9]

def cluster_ratio_ci(col, cluster, B=1000):
    """bootstrap over clusters (videos or authors) of ratio mean_lo/mean_hi"""
    glo = lo.groupby(cluster)[col].agg(['sum', 'size'])
    ghi = hi.groupby(cluster)[col].agg(['sum', 'size'])
    ratios = []
    for _ in range(B):
        slo = glo.sample(len(glo), replace=True, random_state=rng.integers(1e9)).sum()
        shi = ghi.sample(len(ghi), replace=True, random_state=rng.integers(1e9)).sum()
        den = shi['sum'] / shi['size']
        ratios.append((slo['sum'] / slo['size']) / den if den > 0 else np.nan)
    return [float(np.nanpercentile(ratios, 2.5)), float(np.nanpercentile(ratios, 97.5))]

exp_hi = v[v.exp_dec >= 9].e_main.mean()
exp_lo = v[v.exp_dec <= 4].e_main.mean()

# author-level tier version: tier authors by total primary exposure
a_exp = v.groupby('author_id').e_main.sum()
a_tier = pd.Series(exposure_tiers(a_exp.values, 10), index=a_exp.index)
r['a_tier'] = r.author_id.map(a_tier)
alo, ahi = r[r.a_tier <= 4], r[r.a_tier >= 9]
author_view = {
    'hate_ratio': float(alo.is_hate.mean() / ahi.is_hate.mean()),
    'short_play_ratio': float(alo.short_play.mean() / ahi.short_play.mean()),
    'exposure_gap': float(a_exp[a_exp.index.isin(a_tier[a_tier >= 9].index)].mean()
                          / max(a_exp[a_exp.index.isin(a_tier[a_tier <= 4].index)].mean(), 1e-9)),
}

r012 = {
    'decile_table': tab[['n', 'hate', 'hate_wilson_ci', 'short_play', 'sp_wilson_ci', 'click', 'long_view']]
                    .round(5).reset_index().to_dict('records'),
    'video_view': {
        'hate_ratio_bottomhalf_over_topdecile': float(lo.is_hate.mean() / hi.is_hate.mean()),
        'hate_ratio_ci95_video_cluster': cluster_ratio_ci('is_hate', 'video_id'),
        'short_play_ratio': float(lo.short_play.mean() / hi.short_play.mean()),
        'short_play_ratio_ci95': cluster_ratio_ci('short_play', 'video_id'),
        'click_ratio_top_over_bottom': float(hi.click.mean() / lo.click.mean()),
        'per_video_exposure_gap_top_over_bottom': float(exp_hi / max(exp_lo, 1e-9)),
    },
    'author_view': dict(author_view,
                        hate_ratio_ci95_author_cluster=cluster_ratio_ci('is_hate', 'author_id')),
    'note': 'negative-feedback family = is_hate + short_play (<3s); no cancel-follow field in logs. '
            'Tiers by PRIMARY exposure measure; tier 0 = e=0 videos.',
}
print('video_view', r012['video_view'])
print('author_view', r012['author_view'])
save_json('R012_welfare_justification', r012)

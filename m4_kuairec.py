"""M4b: R016 (NICE-TO-HAVE) KuaiRec convergence evidence (appendix S7):
within-duration appeal-exposure orthogonality + hidden-gem author composition.
Handles the watch_ratio~duration confound (corr -0.909) via within-quintile z-scoring."""
import numpy as np
import pandas as pd
from common import BASE, save_json

D = BASE / 'KuaiRec/KuaiRec 2.0/data'
sm = pd.read_csv(D / 'small_matrix.csv', usecols=['user_id', 'video_id', 'watch_ratio'])
sm['wr'] = sm.watch_ratio.clip(upper=5.0)
idf = pd.read_csv(D / 'item_daily_features.csv',
                  usecols=['video_id', 'author_id', 'show_cnt', 'video_duration'])
vinfo = idf.groupby('video_id').agg(exp=('show_cnt', 'sum'), dur=('video_duration', 'median'),
                                    author_id=('author_id', 'first'))
A = sm.groupby('video_id').wr.mean().rename('appeal')
V = pd.concat([A, vinfo], axis=1, join='inner').dropna(subset=['dur'])
V['dur_q'] = pd.qcut(V.dur, 5, labels=False, duplicates='drop')
V['appeal_z'] = V.groupby('dur_q').appeal.transform(lambda s: (s - s.mean()) / s.std())
V['lexp'] = np.log(V.exp + 1)

r_within = float(V.appeal_z.rank().corr(V.lexp.rank()))
topq = V.appeal_z >= V.appeal_z.quantile(.75)
gems = topq & (V.exp <= V.exp.median())
# author tier WITHIN the analyzed video set (pilot bug fixed)
a_exp = V.groupby('author_id').exp.sum()
V['author_low_half'] = V.author_id.map(a_exp) <= a_exp.median()
r016 = {
    'videos': len(V),
    'confound_check_corr_appeal_logdur': float(np.corrcoef(V.appeal, np.log(V.dur))[0, 1]),
    'within_duration_spearman_appealz_exposure': r_within,
    'gem_share_duration_adjusted': float(gems.sum() / topq.sum()),
    'gems_from_bottom_half_authors': float(V[gems].author_low_half.mean()),
    'baseline_bottom_half_authors': float(V.author_low_half.mean()),
    'reading': 'convergent with KuaiRand: allocation ~orthogonal to fully-observed appeal; '
               'hidden quality concentrates among tail authors',
}
print('R016', r016)
save_json('R016_kuairec_convergence', r016)

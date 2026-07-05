"""M2a: R007 gamma family | R008 n-thresholds + attenuation | R009 author aggregation
     | R010 metric family | R011 e=0 treatments."""
import json
import numpy as np
import pandas as pd
from common import (build_video_table, ols, author_table, ar_topk, excess_gini,
                    ppml, fe_dummies, save_json, RESULTS)

v50, _ = build_video_table(min_n=50)

def main_stats(v, q_col='q_click', e_col='e_main', gamma=1.0, agg='portfolio'):
    a = author_table(v, q_col, e_col, gamma, agg)
    ar10 = ar_topk(a, 0.10)[0]
    g_act, g_b, x_diff, xs = excess_gini(a)
    b, r2, _ = ols(np.log(v[e_col].values + 1),
                   np.column_stack([np.ones(len(v)), np.log(v[q_col].values)]))
    return {'AR10': round(ar10, 3), 'gini_actual': round(g_act, 3),
            'gini_benchmark': round(g_b, 3), 'excess_diff': round(x_diff, 3),
            'excess_share': round(xs, 3),
            'beta': round(float(b[1]), 3), 'r2': round(r2, 3)}

# R007: benchmark family gamma
r007 = {f'gamma={g}': main_stats(v50, gamma=g) for g in [0.5, 1.0, 2.0]}
print('R007', json.dumps(r007, indent=1))
save_json('R007_gamma_family', r007)

# R008: n thresholds + attenuation-corrected beta and R2 upper bound
rel = json.load(open(RESULTS / 'R003_reliability.json'))['reliability']
r_sb = rel['click']['r_spearman_brown']
r008 = {}
for thr in [50, 100, 150]:
    vt, _ = build_video_table(min_n=thr)
    s = main_stats(vt)
    s['videos'] = len(vt)
    s['beta_attenuation_corrected'] = round(s['beta'] / r_sb, 3)
    s['r2_reliability_upper_bound'] = round(s['r2'] / r_sb, 3)
    r008[f'n>={thr}'] = s
r008['reliability_click_spearman_brown'] = r_sb
print('R008', json.dumps(r008, indent=1))
save_json('R008_n_thresholds', r008)

# R009: author aggregation dual definition
r009 = {'portfolio_total(main)': main_stats(v50, agg='portfolio'),
        'author_mean(robust)': main_stats(v50, agg='mean')}
print('R009', json.dumps(r009, indent=1))
save_json('R009_author_aggregation', r009)

# R010: metric family
r010 = {m: main_stats(v50, q_col=f'q_{m}') for m in ['click', 'long_view', 'like', 'composite']}
print('R010', json.dumps(r010, indent=1))
save_json('R010_metric_family', r010)

# R011: e=0 treatments — retention (log(e+1), PPML) vs drop-zeros
v_nz = v50[v50.e_main > 0].copy()
b_nz, r2_nz, _ = ols(np.log(v_nz.e_main.values),
                     np.column_stack([np.ones(len(v_nz)), np.log(v_nz.q_click.values)]))
D = fe_dummies(v50)
beta_ppml = ppml(v50.e_main.values, np.column_stack([D, np.log(v50.q_click.values)]))
r011 = {
    'retain_log_e_plus1(main)': main_stats(v50),
    'retain_ppml_beta_fe': round(float(beta_ppml[-1]), 3),
    'drop_zeros': dict(main_stats(v_nz), videos=len(v_nz), dropped=int(len(v50) - len(v_nz))),
    'reading': 'dropping e=0 videos understates concentration iff its gini/AR are lower than retention',
}
print('R011', json.dumps(r011, indent=1))
save_json('R011_zero_exposure_treatments', r011)

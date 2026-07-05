"""M1: R004 benchmark-free layer | R005 benchmark-relative layer | R006 decision gate.
Primary exposure = same-period standard log (e_main), zeros retained."""
import numpy as np
import pandas as pd
from common import (build_video_table, ols, fe_dummies, within_fe_r2, ppml,
                    author_table, ar_topk, excess_gini, oaxaca, cluster_bootstrap,
                    gini, save_json)

MIN_N = 50  # M0 gate confirmed (see R003); escalate to 100 if reliability < 0.5
v, _ = build_video_table(min_n=MIN_N)
x = np.log(v.q_click.values)
y_log = np.log(v.e_main.values + 1)

# ---------- R004: benchmark-free decoupling layer ----------
b_simple, r2_simple, _ = ols(y_log, np.column_stack([np.ones(len(v)), x]))
b_fe, r2_within = within_fe_r2(y_log, x, v)
D = fe_dummies(v)
X_ppml = np.column_stack([D, x])
beta_ppml = ppml(v.e_main.values, X_ppml)
spearman = float(pd.Series(v.q_click).rank().corr(pd.Series(v.e_main).rank()))
below_med_share = float(v.loc[v.q_click <= v.q_click.median(), 'e_main'].sum() / v.e_main.sum())
r004 = {
    'ols_log_e_plus1': {'beta': float(b_simple[1]), 'r2': r2_simple},
    'within_fe(tag,dur)': {'beta': b_fe, 'partial_r2': r2_within},
    'ppml_fe': {'beta_logq': float(beta_ppml[-1])},
    'spearman_q_e': spearman,
    'exposure_share_below_median_appeal': below_med_share,
}
print('R004', r004)
save_json('R004_benchmark_free', r004)

# ---------- R005: benchmark-relative excess concentration ----------
a = author_table(v)                       # portfolio aggregation, gamma=1
ar10, top_e, top_b = ar_topk(a, 0.10)
ar1, _, _ = ar_topk(a, 0.01)
g_act, g_b, x_diff, xs = excess_gini(a)
oax = oaxaca(v)

def _ar10(vb):
    return ar_topk(author_table(vb))[0]

def _excess(vb):
    return excess_gini(author_table(vb))[3]

def _r2(vb):
    yy = np.log(vb.e_main.values + 1)
    xx = np.log(vb.q_click.values)
    return ols(yy, np.column_stack([np.ones(len(vb)), xx]))[1]

boot_ar10 = cluster_bootstrap(v, _ar10, B=1000)
boot_excess = cluster_bootstrap(v, _excess, B=1000)
boot_r2 = cluster_bootstrap(v, _r2, B=500)
r005 = {
    'AR_top10': {'point': ar10, 'top_e_share': top_e, 'top_b_share': top_b, 'boot': boot_ar10},
    'AR_top1': ar1,
    'gini': {'actual': g_act, 'benchmark': g_b, 'excess_diff': x_diff,
             'excess_share': xs, 'boot_excess_share': boot_excess},
    'oaxaca': oax,
    'r2_boot': boot_r2,
    'decile_AR_curve': [],
}
from common import exposure_tiers
adec = a.copy()
adec['dec'] = exposure_tiers(adec.e.values, 10)
for d in sorted(adec.dec.unique()):
    sub = adec[adec.dec == d]
    r005['decile_AR_curve'].append(round(float(sub.e_share.sum() / sub.b_share.sum()), 3))
print('R005 AR10=%.2f %s | excess=%.3f %s | oaxaca=%s' % (
    ar10, boot_ar10['ci95'], xs, boot_excess['ci95'], oax['explained_share']))
save_json('R005_excess_concentration', r005)

# ---------- R006: decision gate ----------
gate = {
    'r2_below_0.25': r2_simple < 0.25,
    'AR10_ci_low_above_2': boot_ar10['ci95'][0] > 2,
    'excess_share_above_0.40': xs > 0.40,
    'oaxaca_unexplained_above_0.70': 1 - oax['explained_share']['pooled'] > 0.70,
}
r006 = {'criteria': gate, 'verdict': 'PASS' if all(gate.values()) else 'REVIEW',
        'headline': {'r2': r2_simple, 'AR10': ar10, 'excess_gini_share': xs,
                     'oaxaca_unexplained': 1 - oax['explained_share']['pooled']}}
print('R006', r006)
save_json('R006_decision_gate', r006)
print('\nM1 GATE:', r006['verdict'])

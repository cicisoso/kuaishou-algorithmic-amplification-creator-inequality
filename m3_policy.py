"""M3: R013 policy readout — appeal-aware epsilon-mix frontier + incidence (main),
uniform/tilt/floor families + Pareto check (appendix)."""
import numpy as np
import pandas as pd
from common import build_video_table, gini, cluster_bootstrap, save_json

v, _ = build_video_table(min_n=50)
q_click = v.q_click.values
q_lv = v.q_long_view.values
auth = v.author_id.values

w_act = v.e_main.values / v.e_main.sum()
w_bench = q_click / q_click.sum()          # appeal-proportional target (gamma=1)
w_uni = np.ones(len(v)) / len(v)

def author_alloc(w):
    return pd.Series(w, index=auth).groupby(level=0).sum()

def summarize(w, name, eps=None):
    aw = author_alloc(w)
    return {
        'policy': name, 'eps': eps,
        'E_click': float(w @ q_click), 'E_long_view': float(w @ q_lv),
        'dE_click_pct': float((w @ q_click) / (w_act @ q_click) - 1) * 100,
        'author_gini': gini(aw.values),
        'tail_survival': float((aw >= 0.5 / len(aw)).mean()),
        'top10_author_share': float(aw.sort_values(ascending=False)
                                    .head(max(1, len(aw) // 10)).sum()),
    }

rows = []
EPS = [0.0] + [i / 100 for i in range(1, 51)]   # full grid 0.01..0.50 per plan
for eps in EPS:
    rows.append(summarize((1 - eps) * w_act + eps * w_bench, 'mix->appeal_prop', eps))
for eps in EPS[1:]:
    rows.append(summarize((1 - eps) * w_act + eps * w_uni, 'mix->uniform(appendix)', eps))
rows.append(summarize(w_bench, 'appeal_prop_full_diagnostic', 1.0))
for alpha in [0.9, 0.8, 0.7, 0.5]:
    wt = w_act ** alpha
    rows.append(summarize(wt / wt.sum(), f'tilt_alpha={alpha}(appendix)'))
for c in [0.1, 0.25, 0.5]:
    wf = np.maximum(w_act, c / len(v))
    rows.append(summarize(wf / wf.sum(), f'floor_c={c}(appendix)'))

base = summarize(w_act, 'actual', 0)
bench_full = summarize(w_bench, 'appeal_prop_full', 1.0)
pareto = {'actual_E_click': base['E_click'], 'benchmark_E_click': bench_full['E_click'],
          'strict_dominance': bool(bench_full['E_click'] >= base['E_click'] and
                                   bench_full['author_gini'] < base['author_gini']),
          'reading': 'no strict dominance expected (cheap lunch, not free lunch)'}

# cluster-bootstrap CI at the headline point eps=0.2 (appeal-aware)
boot_de = cluster_bootstrap(v, lambda vb: ((0.8 * (vb.e_main.values / max(vb.e_main.sum(), 1e-12))
                                            + 0.2 * (vb.q_click.values / vb.q_click.sum())) @ vb.q_click.values)
                                          / ((vb.e_main.values / max(vb.e_main.sum(), 1e-12)) @ vb.q_click.values) - 1,
                            B=500)
def _dgini_fn(vb):
    wa = vb.e_main.values / max(vb.e_main.sum(), 1e-12)
    wb = vb.q_click.values / vb.q_click.sum()
    w = 0.8 * wa + 0.2 * wb
    aw = pd.Series(w, index=vb.author_id.values).groupby(level=0).sum()
    awa = pd.Series(wa, index=vb.author_id.values).groupby(level=0).sum()
    return gini(aw.values) / gini(awa.values) - 1
boot_dg = cluster_bootstrap(v, _dgini_fn, B=500)

r013 = {'baseline': base, 'frontier': rows, 'pareto_check_appendix': pareto,
        'headline_eps0.2': {'dE_click_pct_boot': {k: (val * 100 if k == 'mean' else [x * 100 for x in val])
                                                  for k, val in boot_de.items()},
                            'dGini_pct_boot': {k: (val * 100 if k == 'mean' else [x * 100 for x in val])
                                               for k, val in boot_dg.items()}}}
hl = [r for r in rows if r['policy'] == 'mix->appeal_prop' and r['eps'] == 0.2][0]
print('R013 eps=0.2 appeal-aware: dE_click=%.2f%%, Gini %.3f->%.3f, top10 share %.3f->%.3f' % (
    hl['dE_click_pct'], base['author_gini'], hl['author_gini'],
    base['top10_author_share'], hl['top10_author_share']))
save_json('R013_policy_frontier', r013)

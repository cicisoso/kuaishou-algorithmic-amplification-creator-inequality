"""Publication figures for the NC manuscript (Fig 1-4 + Table 1 data).
Okabe-Ito colorblind-safe palette; vector PDF + PNG preview; seed-fixed inputs."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from common import build_video_table, author_table, ols

OI = {'blue': '#0072B2', 'verm': '#D55E00', 'green': '#009E73', 'orange': '#E69F00',
      'sky': '#56B4E9', 'purple': '#CC79A7', 'grey': '#666666'}
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.4,
    'figure.dpi': 200,
})
R = Path('results')
OUT = Path('../paper/figures')
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4

v, _ = build_video_table(min_n=50)
a = author_table(v)

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=300)
    plt.close(fig)
    print('saved', name)

# ---------------- Fig 1: design schematic + decoupling hexbin ----------------
# Panel a is a native-vector matplotlib schematic (no generative-AI imagery):
# one fixed pool -> two exposure regimes on the same users/feed/period, drawn
# as impression distributions over the same videos -> compared through the
# appeal-proportional benchmark (excess concentration).

def draw_design_schematic(ax):
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
    CH, SC = '#333333', '#3d3d3d'
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 10)
    ax.set_aspect('equal'); ax.set_anchor('W'); ax.axis('off')

    def arrow(p0, p1, color='#4a4a4a', lw=1.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=7,
                     lw=lw, color=color, shrinkA=0, shrinkB=0))

    T = {}
    # fixed pool: one row of video tiles, the substrate shared by both regimes
    T['pool'] = ax.text(6.75, 9.72, 'Fixed pool: 7,583 same-age videos',
                        fontsize=6.4, fontweight='bold', color=CH,
                        ha='center', va='center')
    tw, tg = 0.72, 0.20
    x0p = 6.75 - (10 * tw + 9 * tg) / 2
    for k in range(10):
        ax.add_patch(FancyBboxPatch((x0p + k * (tw + tg), 8.5), tw, 0.9,
                     boxstyle='round,pad=0,rounding_size=0.12',
                     facecolor='#EFEFEF', edgecolor='#9E9E9E', lw=0.8))
    # one cohort, two regimes
    arrow((3.3, 8.32), (3.3, 7.12))
    arrow((10.2, 8.32), (10.2, 7.12))
    T['c1'] = ax.text(6.75, 8.02, 'shown to the same 27,285 users',
                      fontsize=5.8, color=SC, ha='center', va='center')
    T['c2'] = ax.text(6.75, 7.44, 'same feed, same 17-day period',
                      fontsize=5.8, color=SC, ha='center', va='center')
    # the two regimes, drawn as impression distributions over the SAME videos
    rand_h = [0.97, 1.03, 0.94, 1.02, 0.98, 0.93, 1.00, 0.96, 1.04, 0.95]
    algo_h = [0.05, 0.11, 0.48, 1.00, 0.07, 0.03, 0.00, 0.30, 0.09, 0.00]
    for x0, col, tint, head, hs, l1, l2, out, pre in [
            (0.25, OI['verm'], '#FDF1E7', 'Uniform random insertion', rand_h,
             '1.19M impressions in total', '≈156 per video, all measured',
             '$\\to$ unbiased appeal $\\hat{q}_v$', 'r'),
            (7.15, OI['blue'], '#EAF3FA', 'Standard recommender', algo_h,
             'exposure concentrates', 'on a few of the same videos',
             '$\\to$ realized allocation $e_v$', 'b')]:
        ax.add_patch(FancyBboxPatch((x0, 2.3), 6.1, 4.7,
                     boxstyle='round,pad=0,rounding_size=0.28',
                     facecolor=tint, edgecolor=col, lw=0.9))
        T[pre + 'h'] = ax.text(x0 + 0.4, 6.5, head, fontsize=6.4,
                               fontweight='bold', color=col, va='center')
        for k, h in enumerate(hs):
            if h > 0:
                ax.add_patch(Rectangle((x0 + 0.54 + k * 0.52, 4.35), 0.34,
                             1.55 * h, facecolor=col, edgecolor='none'))
        ax.plot([x0 + 0.4, x0 + 5.7], [4.33, 4.33], color='#8a8a8a', lw=0.7,
                solid_capstyle='round')
        T[pre + '1'] = ax.text(x0 + 0.4, 3.80, l1, fontsize=5.8, color=SC, va='center')
        T[pre + '2'] = ax.text(x0 + 0.4, 3.28, l2, fontsize=5.8, color=SC, va='center')
        T[pre + 'o'] = ax.text(x0 + 0.4, 2.72, out, fontsize=6.2,
                               fontweight='bold', color=col, va='center')
    # converge on the estimand
    for sx in (3.3, 10.2):
        ax.plot([sx, sx], [2.22, 1.62], color='#4a4a4a', lw=0.95)
    ax.plot([3.3, 10.2], [1.62, 1.62], color='#4a4a4a', lw=0.95,
            solid_capstyle='round')
    arrow((6.75, 1.62), (6.75, 1.16))
    T['ft'] = ax.text(6.75, 0.86, 'Excess concentration', fontsize=6.4,
                      fontweight='bold', color=CH, ha='center', va='center')
    T['fs'] = ax.text(6.75, 0.34,
                      'realized allocation vs appeal-proportional benchmark',
                      fontsize=5.8, color=SC, ha='center', va='center')
    # auto-fit, then per-group harmonized font sizes
    ax.figure.canvas.draw()
    ren = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    def fit_w(key, w_max):
        t = T[key]
        while t.get_fontsize() > 4.6 and \
                t.get_window_extent(ren).transformed(inv).width > w_max:
            t.set_fontsize(t.get_fontsize() - 0.15)
    fit_w('pool', 12.9); fit_w('ft', 12.9); fit_w('fs', 12.9)
    for k in ('c1', 'c2'):
        fit_w(k, 6.2)
    for k in ('rh', 'r1', 'r2', 'ro', 'bh', 'b1', 'b2', 'bo'):
        fit_w(k, 5.55)
    for grp in [('rh', 'bh'), ('r1', 'r2', 'b1', 'b2'), ('ro', 'bo'), ('c1', 'c2')]:
        m = min(T[k].get_fontsize() for k in grp)
        for k in grp:
            T[k].set_fontsize(m)

fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 62 * MM),
                         gridspec_kw={'width_ratios': [1, 1.15]})
ax = axes[0]
draw_design_schematic(ax)
ax.set_title('a  Identification design', loc='left', fontweight='bold')

ax = axes[1]  # hexbin decoupling
ax.set_title('b  Allocation is nearly decoupled from appeal', loc='left', fontweight='bold')
x = np.log10(v.q_click.values)
y = np.log10(v.e_main.values + 1)
hb = ax.hexbin(x, y, gridsize=38, cmap='Blues', mincnt=1, linewidths=0.1)
b, r2, _ = ols(np.log(v.e_main.values + 1), np.column_stack([np.ones(len(v)), np.log(v.q_click.values)]))
xs = np.linspace(x.min(), x.max(), 50)
ys = (b[0] + b[1] * (xs * np.log(10))) / np.log(10)
ax.plot(xs, ys, color=OI['verm'], lw=1.6)
ax.text(0.03, 0.95, f'$R^2$ = 0.135\nbelow-median appeal videos\nreceive 24.7% of exposure',
        transform=ax.transAxes, va='top', fontsize=7,
        bbox=dict(facecolor='white', edgecolor='#CCCCCC', boxstyle='round,pad=0.3', lw=0.6))
ax.set_xlabel('Unbiased appeal under random exposure, $\\log_{10}\\hat{q}_v$ (click)')
ax.set_ylabel('Algorithmic exposure, $\\log_{10}(e_v+1)$')
cb = fig.colorbar(hb, ax=ax, shrink=0.85, pad=0.02)
cb.set_label('videos', fontsize=7)
cb.ax.tick_params(labelsize=6.5)
cb.outline.set_linewidth(0.4)
save(fig, 'fig1_design_decoupling')

# ---------------- Fig 2: decile AR curve + Lorenz ----------------
r005 = json.load(open(R / 'R005_excess_concentration.json'))
fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 60 * MM))
ax = axes[0]
ax.set_title('a  Excess-concentration ratio by creator decile', loc='left', fontweight='bold')
curve = r005['decile_AR_curve']
ax.plot(range(1, 11), curve, marker='o', ms=4, color=OI['blue'], zorder=3)
ax.axhline(1, color=OI['grey'], lw=0.8, ls='--')
ax.text(10, curve[-1], f'  {curve[-1]:.2f}×', va='center', color=OI['blue'], fontsize=7.5)
ax.text(1.1, 1.06, 'appeal-proportional benchmark (ratio = 1)', color=OI['grey'], fontsize=6.6)
ax.set_yscale('symlog', linthresh=0.1)
ax.set_yticks([0, 0.1, 0.5, 1, 2, 4])
ax.set_yticklabels(['0', '0.1', '0.5', '1', '2', '4'])
ax.set_xticks(range(1, 11))
ax.set_xlabel('Creator decile by realized exposure (1 = lowest, incl. zero-exposure tier)')
ax.set_ylabel('Actual / benchmark share')

ax = axes[1]
ax.set_title('b  Lorenz curves: actual vs benchmark allocation', loc='left', fontweight='bold')
def lorenz(w):
    s = np.sort(np.asarray(w)); c = np.cumsum(s) / s.sum()
    return np.insert(np.arange(1, len(s) + 1) / len(s), 0, 0), np.insert(c, 0, 0)
px, py = lorenz(a.e_share.values)
bx, by = lorenz(a.b_share.values)
ax.plot([0, 1], [0, 1], color=OI['grey'], lw=0.8, ls=':', label='perfect equality')
ax.plot(bx, by, color=OI['green'], lw=1.4, label='appeal-proportional benchmark (Gini 0.300)')
ax.plot(px, py, color=OI['blue'], lw=1.4, label='actual allocation (Gini 0.749)')
ax.fill(np.concatenate([px, bx[::-1]]), np.concatenate([py, by[::-1]]),
        color=OI['sky'], alpha=0.30, lw=0)
ax.text(0.42, 0.30, 'excess concentration\n59.9% of actual Gini', fontsize=7, ha='center', color=OI['blue'])
ax.set_xlabel('Cumulative share of creators')
ax.set_ylabel('Cumulative share of exposure')
ax.legend(frameon=False, loc='upper left', fontsize=6.4)
save(fig, 'fig2_excess_concentration')

# ---------------- Fig 3: negative feedback ----------------
r012 = json.load(open(R / 'R012_welfare_justification.json'))
tab = pd.DataFrame(r012['decile_table'])
fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 58 * MM), gridspec_kw={'width_ratios': [1.3, 1]})
ax = axes[0]
ax.set_title('a  Negative feedback under random exposure is nearly flat', loc='left', fontweight='bold')
ci = np.array([c for c in tab.hate_wilson_ci])
ax.errorbar(tab.exp_dec + 1, tab.hate * 100, yerr=[(tab.hate - ci[:, 0]) * 100, (ci[:, 1] - tab.hate) * 100],
            marker='o', ms=3.5, color=OI['verm'], lw=1.2, elinewidth=0.8, capsize=2, label='hate rate')
spci = np.array([c for c in tab.sp_wilson_ci])
ax.errorbar(tab.exp_dec + 1, tab.short_play * 100 / 10,
            yerr=[(tab.short_play - spci[:, 0]) * 100 / 10, (spci[:, 1] - tab.short_play) * 100 / 10],
            marker='s', ms=3.2, color=OI['orange'], lw=1.1, elinewidth=0.8, capsize=2,
            label='short-play rate ÷ 10')
ax.set_xticks(range(1, 11))
ax.set_xlabel('Video exposure decile (1 = lowest incl. zero-exposure tier)')
ax.set_ylabel('Rate under random exposure (%)')
ax.legend(frameon=False, loc='upper right', fontsize=6.6)
ax = axes[1]
ax.set_title('b  Ratios: feedback vs exposure', loc='left', fontweight='bold')
vals = [r012['video_view']['hate_ratio_bottomhalf_over_topdecile'],
        r012['video_view']['short_play_ratio'],
        r012['video_view']['per_video_exposure_gap_top_over_bottom']]
labs = ['hate\n(bottom/top)', 'short-play\n(bottom/top)', 'exposure gap\n(top/bottom)']
cols = [OI['verm'], OI['orange'], OI['blue']]
bars = ax.bar(labs, vals, color=cols, width=0.62)
ax.set_yscale('log')
ax.set_ylim(0.5, 200)
for bar, val in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f'{val:.2f}×' if val < 10 else f'{val:.0f}×',
            ha='center', fontsize=7.5)
ax.axhline(1, color=OI['grey'], lw=0.8, ls='--')
ax.set_ylabel('Ratio (log scale)')
save(fig, 'fig3_welfare_test')

# ---------------- Fig 4: policy frontier + incidence ----------------
r013 = json.load(open(R / 'R013_policy_frontier.json'))
fr = pd.DataFrame(r013['frontier'])
ap = fr[fr.policy == 'mix->appeal_prop'].sort_values('eps')
un = fr[fr.policy == 'mix->uniform(appendix)'].sort_values('eps')
base_g = r013['baseline']['author_gini']
fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 58 * MM), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
ax.set_title('a  Offline efficiency–fairness frontier (composition effect)', loc='left', fontweight='bold')
gx_ap = (1 - ap.author_gini / base_g) * 100
gx_un = (1 - un.author_gini / base_g) * 100
ax.plot(gx_ap, -ap.dE_click_pct, color=OI['blue'], lw=1.5, label='appeal-aware mixing')
ax.plot(gx_un, -un.dE_click_pct, color=OI['verm'], lw=1.5, ls='--', label='uniform mixing')
for eps in [0.10, 0.20]:
    row = ap[np.isclose(ap.eps, eps)].iloc[0]
    gx = (1 - row.author_gini / base_g) * 100
    ax.scatter([gx], [-row.dE_click_pct], color=OI['blue'], s=18, zorder=3)
    ax.annotate(f'$\\varepsilon$={eps:.0%}\n(−{-row.dE_click_pct:.2f}% clicks, −{gx:.1f}% Gini)'.replace('−-', '−'),
                (gx, -row.dE_click_pct), textcoords='offset points', xytext=(6, -14), fontsize=6.6)
ax.set_xlabel('Creator-Gini reduction (%)')
ax.set_ylabel('Expected per-impression click loss (%)')
ax.legend(frameon=False, loc='upper left', fontsize=6.8)
ax.set_xlim(0, 45); ax.set_ylim(-0.2, 12)
ax = axes[1]
ax.set_title('b  Who pays: incidence at $\\varepsilon$ = 20%', loc='left', fontweight='bold')
row = ap[np.isclose(ap.eps, 0.20)].iloc[0]
groups = ['top-10%\ncreators', 'remaining 90%\ncreators']
before = [r013['baseline']['top10_author_share'] * 100, (1 - r013['baseline']['top10_author_share']) * 100]
after = [row.top10_author_share * 100, (1 - row.top10_author_share) * 100]
xpos = np.arange(2)
ax.bar(xpos - 0.17, before, width=0.32, color='#B8CFE5', label='actual')
ax.bar(xpos + 0.17, after, width=0.32, color=OI['blue'], label='$\\varepsilon$=20% appeal-aware')
for i, (bv, av) in enumerate(zip(before, after)):
    ax.text(i - 0.17, bv + 1, f'{bv:.0f}%', ha='center', fontsize=7)
    ax.text(i + 0.17, av + 1, f'{av:.0f}%', ha='center', fontsize=7)
ax.set_xticks(xpos); ax.set_xticklabels(groups)
ax.set_ylabel('Share of exposure (%)')
ax.set_ylim(0, 75)
ax.legend(frameon=False, fontsize=6.6)
save(fig, 'fig4_policy_frontier')

# ---------------- Table 1 data (three exposure measures) ----------------
r014 = json.load(open(R / 'R014_exposure_measures.json'))
json.dump(r014, open(OUT / 'table1_data.json', 'w'), indent=1)
print('table1 data exported')
print('ALL FIGURES DONE')

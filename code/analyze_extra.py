"""Exploratory/robustness analyses on Part A: win rates, effect sizes, mean ranks, crossover sizes, utility frontier. Usage: python analyze_extra.py [OUT]"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'; FIG, TAB = f'{OUT}/figs', f'{OUT}/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
A = pd.read_csv(f'{OUT}/results_A.csv'); A['nn'] = A.n.astype(str)
M = ['flat_knn', 'flat_cent', 'flat_lr', 'hier_hard_lr', 'hier_soft_lr', 'hier_knn']; NS = ['1', '2', '5', '10', '20', 'all']
# 1 mean rank across (dataset, n, seed) per metric
rk = []
for met in ['top1', 'top3', 'graceful', 'auroc', 'util_menu_l3']:
    w = A.pivot_table(index=['ds', 'nn', 'seed'], columns='method', values=met)[M]
    r = w.rank(axis=1, ascending=False).mean(); rk.append(r.rename(met))
R = pd.concat(rk, axis=1).round(2); R.to_csv(f'{TAB}/X_mean_rank.csv'); open(f'{TAB}/X_mean_rank.md', 'w').write(R.to_markdown())
# 2 win rate and Cohen's dz for structure contrasts per dataset and n
rows = []
for ds in A.ds.unique():
    for n in NS:
        g = A[(A.ds == ds) & (A.nn == n)]
        if g.empty: continue
        w = g.pivot_table(index='seed', columns='method', values='top1')
        for a, b in [('hier_soft_lr', 'flat_lr'), ('hier_hard_lr', 'flat_lr'), ('hier_knn', 'flat_knn'), ('flat_knn', 'flat_lr')]:
            d = (w[a] - w[b]).dropna(); rows.append(dict(ds=ds, n=n, contrast=f'{a} - {b}', mean_pts=round(100 * d.mean(), 2), win_rate=round((d > 0).mean(), 2), cohen_dz=round(d.mean() / (d.std(ddof=1) + 1e-12), 2)))
X = pd.DataFrame(rows); X.to_csv(f'{TAB}/X_effect_sizes.csv', index=False); open(f'{TAB}/X_effect_sizes.md', 'w').write(X.to_markdown(index=False))
# 3 crossover: smallest n where hier_soft_lr >= flat_lr and where flat_lr >= flat_knn
# 4 heatmap of hier_soft_lr - flat_lr top1 and graceful over (ds, n)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a_, met, t in zip(ax, ['top1', 'graceful'], ['top-1 difference (points)', 'graceful-rate difference (points)']):
    H = pd.DataFrame({ds: {n: 100 * (lambda w: (w.hier_soft_lr - w.flat_lr).mean())(A[(A.ds == ds) & (A.nn == n)].pivot_table(index='seed', columns='method', values=met)) for n in NS if not A[(A.ds == ds) & (A.nn == n)].empty} for ds in A.ds.unique()}).T[NS]
    im = a_.imshow(H.values, cmap='RdBu', vmin=-25, vmax=25, aspect='auto'); a_.set_xticks(range(len(NS))); a_.set_xticklabels(NS); a_.set_yticks(range(len(H))); a_.set_yticklabels(H.index); a_.set_xlabel('examples per entry'); a_.set_title('hier_soft_lr - flat_lr: ' + t, fontsize=9)
    for i in range(H.shape[0]):
        for j in range(H.shape[1]): a_.text(j, i, f'{H.values[i, j]:.1f}', ha='center', va='center', fontsize=8)
fig.colorbar(im, ax=ax); fig.savefig(f'{FIG}/fig15_structure_effect_heatmap.png', dpi=160, bbox_inches='tight'); plt.close(fig)
# 5 utility frontier: lambda sweep at all data
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a_, ds in zip(ax, ['b77', 'clinc', 'hwu']):
    g = A[(A.ds == ds) & (A.nn == 'all')]
    for m in M: a_.plot([1, 3, 10], [g[g.method == m][f'util_menu_l{l}'].mean() for l in (1, 3, 10)], 'o-', label=m)
    a_.set_xscale('log'); a_.set_xticks([1, 3, 10]); a_.set_xticklabels([1, 3, 10]); a_.set_xlabel('penalty lambda'); a_.set_ylabel('mixed-stream utility (menu)'); a_.set_title(ds); a_.grid(alpha=.3)
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{FIG}/fig16_utility_vs_lambda.png', dpi=160)
print(R.to_markdown()); print(X[X.n.isin(['1', 'all'])].to_markdown(index=False))

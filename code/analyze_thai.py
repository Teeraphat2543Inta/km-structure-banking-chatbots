"""Part T analysis: Thai vs English, character vs newmm features, flat vs hierarchical. Usage: python analyze_thai.py [OUT]"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'; FIG, TAB = f'{OUT}/figs', f'{OUT}/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
T = pd.read_csv(f'{OUT}/results_T.csv'); rng = np.random.default_rng(3); B = 4000
def ci(x):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def fmt(x): m, a, b = ci(x); return f'{m:.3f} [{a:.3f}, {b:.3f}]'
M = ['flat_knn', 'flat_cent', 'flat_lr', 'hier_hard_lr', 'hier_soft_lr', 'hier_knn']
rows = []
for (lang, n, m), g in T.groupby(['lang', 'n', 'method']):
    rows.append(dict(lang=lang, n=n, method=m, top1=fmt(g.top1), top3=fmt(g.top3), cat_acc=fmt(g.cat_acc), graceful=fmt(g.graceful), auroc=fmt(g.auroc), util_menu_l3=fmt(g.util_menu_l3)))
R = pd.DataFrame(rows); R.to_csv(f'{TAB}/T_main.csv', index=False); open(f'{TAB}/T_main.md', 'w').write(R.to_markdown(index=False))
# paired differences per seed
def pv(lang, n, m, col): return T[(T.lang == lang) & (T.n == n) & (T.method == m)].sort_values('seed')[col].values
D = []
for n in (1, 2, 4):
    for m in M:
        for a, b, lab in [('th_newmm', 'th_char', 'newmm - char (Thai)'), ('th_char', 'en', 'Thai char - English'), ('th_newmm', 'en', 'Thai newmm - English')]:
            D.append(dict(n=n, method=m, contrast=lab, top1=fmt(pv(a, n, m, 'top1') - pv(b, n, m, 'top1')), auroc=fmt(pv(a, n, m, 'auroc') - pv(b, n, m, 'auroc'))))
D = pd.DataFrame(D); D.to_csv(f'{TAB}/T_contrasts.csv', index=False); open(f'{TAB}/T_contrasts.md', 'w').write(D.to_markdown(index=False))
# structure effect inside each language: hier_soft_lr - flat_lr, hier_knn - flat_knn
S = []
for lang in T.lang.unique():
    for n in (1, 2, 4):
        for a, b in [('hier_soft_lr', 'flat_lr'), ('hier_hard_lr', 'flat_lr'), ('hier_knn', 'flat_knn')]:
            S.append(dict(lang=lang, n=n, contrast=f'{a} - {b}', top1=fmt(pv(lang, n, a, 'top1') - pv(lang, n, b, 'top1')), graceful=fmt(pv(lang, n, a, 'graceful') - pv(lang, n, b, 'graceful')), auroc=fmt(pv(lang, n, a, 'auroc') - pv(lang, n, b, 'auroc'))))
S = pd.DataFrame(S); S.to_csv(f'{TAB}/T_structure.csv', index=False); open(f'{TAB}/T_structure.md', 'w').write(S.to_markdown(index=False))
col = {'en': '#1f77b4', 'th_char': '#d62728', 'th_newmm': '#2ca02c'}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a_, met, t in zip(ax, ['top1', 'graceful', 'auroc'], ['Top-1 accuracy', 'Graceful rate P(category right | wrong)', 'OOS AUROC']):
    for j, lang in enumerate(['en', 'th_char', 'th_newmm']):
        v = [T[(T.lang == lang) & (T.method == m) & (T.n == 2)][met].mean() for m in M]; e = [ci(T[(T.lang == lang) & (T.method == m) & (T.n == 2)][met])[1:] for m in M]
        v = np.array(v); e = np.array(e); a_.bar(np.arange(6) + (j - 1) * .27, v, .27, yerr=[v - e[:, 0], e[:, 1] - v], color=col[lang], label=lang, capsize=2)
    a_.set_xticks(range(6)); a_.set_xticklabels(M, rotation=35, ha='right', fontsize=8); a_.set_title(t + ' (2 examples/entry)'); a_.grid(alpha=.3, axis='y')
ax[0].legend(); fig.tight_layout(); fig.savefig(f'{FIG}/fig13_thai_vs_english.png', dpi=160); plt.close(fig)
fig, a_ = plt.subplots(figsize=(6, 4.2))
for lang in col:
    for m, ls in [('flat_lr', '--'), ('hier_soft_lr', '-')]:
        a_.plot((1, 2, 4), [T[(T.lang == lang) & (T.method == m) & (T.n == n)].top1.mean() for n in (1, 2, 4)], ls, marker='o', color=col[lang], label=f'{lang} {m}')
a_.set_xscale('log', base=2); a_.set_xticks([1, 2, 4]); a_.set_xticklabels([1, 2, 4]); a_.set_xlabel('examples per KM entry'); a_.set_ylabel('top-1'); a_.legend(fontsize=7); a_.grid(alpha=.3); fig.tight_layout(); fig.savefig(f'{FIG}/fig14_thai_learning_curve.png', dpi=160)
print(open(f'{TAB}/T_contrasts.md').read()[:3500]); print(open(f'{TAB}/T_structure.md').read())

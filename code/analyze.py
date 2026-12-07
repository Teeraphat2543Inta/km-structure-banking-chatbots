"""Aggregates out/results_*.csv -> tables (markdown/csv), figures (png), hypothesis report (hypotheses.md/json)."""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else HERE + '/out'
FIG, TAB = f'{OUT}/figs', f'{OUT}/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
rng = np.random.default_rng(2026); B = 4000
R = {p: pd.read_csv(f'{OUT}/results_{p}.csv') for p in 'ABCD' if os.path.exists(f'{OUT}/results_{p}.csv')}
NORD = ['1', '2', '5', '10', '20', 'all']
COL = {'flat_knn': '#1f77b4', 'flat_cent': '#17becf', 'flat_lr': '#d62728', 'hier_hard_lr': '#2ca02c', 'hier_soft_lr': '#98df8a', 'hier_knn': '#9467bd'}
LS = {m: ('--' if m.startswith('flat') else '-') for m in COL}
DSN = {'b77': 'Banking77 (finance)', 'clinc': 'CLINC150', 'hwu': 'HWU64'}

def boot(x):
    x = np.asarray(pd.Series(x).dropna(), float)
    if len(x) == 0: return (np.nan,) * 3
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def bm(x): m, a, b = boot(x); return m, a, b, x
def fmt(x, pct=True):
    m, a, b = boot(x); k = 100 if pct else 1; d = 1 if pct else 3
    return f'{m*k:.{d}f} [{a*k:.{d}f}, {b*k:.{d}f}]'
def wide(df, idx, col, val): return df.pivot_table(index=idx, columns=col, values=val)
def paired(df, a, b, col, val, keys=('ds', 'n', 'seed')):
    w = df.pivot_table(index=list(keys), columns=col, values=val); return (w[a] - w[b]).dropna()
def pboot(d, thr, side):
    """bootstrap one-sided p that mean(d) violates the claim: side='>' claim mean>thr; '<' claim mean<thr"""
    d = np.asarray(d, float); m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return (np.mean(m <= thr) if side == '>' else np.mean(m >= thr)) + 1 / B

# ------------------------------------------------------------ Part A tables + figures
H = {}
if 'A' in R:
    A = R['A']; A['nn'] = A.n.astype(str)
    rows = []
    for (ds, n, m), g in A.groupby(['ds', 'nn', 'method']):
        r = dict(ds=ds, n=n, method=m, n_km=g.n_km.mean())
        for c in ['top1', 'top3', 'cat_acc', 'graceful', 'sel_acc', 'auroc', 'oos_accept', 'util_abs_l3', 'util_menu_l3']:
            r[c] = fmt(g[c], pct=c not in ('auroc',) and not c.startswith('util')) if c in g and g[c].notna().any() else ''
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f'{TAB}/A_main.csv', index=False)
    with open(f'{TAB}/A_main.md', 'w') as f:
        for ds in DSN:
            f.write(f'\n### {DSN[ds]} (mean over draws, 95% bootstrap CI; accuracy in %)\n\n')
            t = T[T.ds == ds].copy(); t['n'] = pd.Categorical(t.n, NORD, True); t = t.sort_values(['n', 'method']).drop(columns='ds')
            f.write(t.to_markdown(index=False))
    # learning curves
    def curves(metric, ylabel, fname, pct=True, fn=None):
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
        for a, ds in zip(ax, DSN):
            for m in COL:
                g = A[(A.ds == ds) & (A.method == m)]
                if metric not in g or g[metric].notna().sum() == 0: continue
                xs, mu, lo, hi = [], [], [], []
                for n in NORD:
                    v = g[g.nn == n][metric]
                    if len(v.dropna()) == 0: continue
                    mm, aa, bb = boot(v); xs.append(NORD.index(n)); mu.append(mm); lo.append(aa); hi.append(bb)
                k = 100 if pct else 1
                a.plot(xs, np.array(mu) * k, LS[m], color=COL[m], marker='o', ms=4, label=m); a.fill_between(xs, np.array(lo) * k, np.array(hi) * k, color=COL[m], alpha=.15)
            a.set_xticks(range(len(NORD))); a.set_xticklabels(NORD); a.set_xlabel('example questions per KM entry'); a.set_title(DSN[ds]); a.grid(alpha=.3)
        ax[0].set_ylabel(ylabel); ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f'{FIG}/{fname}.png', dpi=160); plt.close(fig)
    curves('top1', 'top-1 accuracy (%)', 'fig1_top1_vs_n'); curves('graceful', 'P(category correct | wrong answer) (%)', 'fig2_graceful_vs_n')
    curves('auroc', 'AUROC in-scope vs out-of-scope', 'fig3_auroc_vs_n', pct=False); curves('top3', 'top-3 accuracy (%)', 'fig4_top3_vs_n')
    A['gain_menu'] = A.util_menu_l3 - A.util_abs_l3; curves('util_menu_l3', 'mixed-stream utility, menu fallback (λ=3)', 'fig5_utility_menu_vs_n', pct=False)
    # utility bars at n=all, lambda sweep
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for a, ds in zip(ax, DSN):
        g = A[(A.ds == ds) & (A.nn == 'all')]; w = 0.12
        for j, m in enumerate(COL):
            gm = g[g.method == m]
            for i, lam in enumerate((1, 3, 10)):
                a.bar(i + (j - 2.5) * w, gm[f'util_menu_l{lam}'].mean(), w, color=COL[m], label=m if i == 0 else None)
        a.set_xticks(range(3)); a.set_xticklabels(['λ=1', 'λ=3', 'λ=10']); a.set_title(DSN[ds] + ' (all data, menu)'); a.grid(alpha=.3, axis='y')
    ax[0].set_ylabel('mixed-stream utility'); ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f'{FIG}/fig6_utility_lambda.png', dpi=160); plt.close(fig)

    b = A[A.ds == 'b77']
    # H1
    ba = b[b.nn == 'all']; ds_ = {k: paired(ba, x, y, 'method', 'top1') for k, (x, y) in {'lr-hard': ('flat_lr', 'hier_hard_lr'), 'lr-soft': ('flat_lr', 'hier_soft_lr'), 'hard-soft': ('hier_hard_lr', 'hier_soft_lr')}.items()}
    ci = {k: boot(v) for k, v in ds_.items()}
    p1 = max(max(pboot(v, .01, '<'), pboot(-v, .01, '<')) for v in ds_.values())
    H['H1'] = dict(claim='Banking77, all data: flat_lr, hier_hard_lr, hier_soft_lr within ±1 pt top-1', result={k: [round(x * 100, 2) for x in v] for k, v in ci.items()},
                   supported=bool(all(v[1] > -.01 and v[2] < .01 for v in ci.values())), p=p1)
    # H2
    res = {}; ok = True; ps = []
    for n in ('1', '2'):
        g = b[b.nn == n]; w = g.pivot_table(index='seed', columns='method', values='top1'); d = np.maximum(w.flat_knn, w.flat_cent) - w.flat_lr
        res[n] = [round(x * 100, 2) for x in boot(d)]; ok &= boot(d)[1] >= .02; ps.append(pboot(d, .02, '>'))
    H['H2'] = dict(claim='Cold start n<=2: best of kNN/centroid beats flat_lr by >=2 pts', result=res, supported=bool(ok), p=max(ps))
    # H3
    res = {}; ok = True; ps = []
    for ds in DSN:
        g = A[(A.ds == ds) & (A.nn == 'all')]
        for m in ('hier_hard_lr', 'hier_soft_lr'):
            d = paired(g, m, 'flat_lr', 'method', 'graceful'); res[f'{ds}:{m}'] = [round(x * 100, 2) for x in boot(d)]
            if ds == 'b77': ok &= boot(d)[1] >= .05; ps.append(pboot(d, .05, '>'))
    H['H3'] = dict(claim='Given a wrong answer, P(category correct) >=5 pts higher for hierarchical (curated/official) vs flat_lr (confirmatory on Banking77, all data; others exploratory)', result=res, supported=bool(ok), p=max(ps))
    # H6
    g = ba; d1 = paired(g, 'hier_soft_lr', 'flat_lr', 'method', 'auroc'); d2 = paired(g, 'flat_knn', 'flat_lr', 'method', 'auroc')
    c1, c2 = boot(d1), boot(d2); p6 = max(pboot(d1, .02, '<'), pboot(-d1, .02, '<'), pboot(d2, 0, '<'))
    H['H6'] = dict(claim='AUROC: soft-hier within ±0.02 of flat_lr; kNN < flat_lr (Banking77, all data)', result=dict(soft_minus_lr=[round(x, 4) for x in c1], knn_minus_lr=[round(x, 4) for x in c2]),
                   supported=bool(c1[1] > -.02 and c1[2] < .02 and c2[2] < 0), p=p6)
    # H7
    res = {}; ok = True; ps = []
    for m in COL:
        d = paired(ba, m, m, 'method', 'util_menu_l3') if False else (ba[ba.method == m].set_index('seed').util_menu_l3 - ba[ba.method == m].set_index('seed').util_abs_l3)
        res[m] = [round(x, 4) for x in boot(d)]; ok &= boot(d)[1] > 0; ps.append(pboot(d, 0, '>'))
    H['H7'] = dict(claim='Menu fallback raises mixed-stream utility at λ=3 for every method (Banking77, all data)', result=res, supported=bool(ok), p=max(ps))
    # extra exploratory: menu gain across datasets / lambdas
    ex = []
    for ds in DSN:
        for n in ('5', 'all'):
            for lam in (1, 3, 10):
                for m in COL:
                    g = A[(A.ds == ds) & (A.nn == n) & (A.method == m)]; d = g.set_index('seed')[f'util_menu_l{lam}'] - g.set_index('seed')[f'util_abs_l{lam}']
                    ex.append(dict(ds=ds, n=n, lam=lam, method=m, menu_gain=fmt(d, False)))
    pd.DataFrame(ex).to_csv(f'{TAB}/A_menu_gain.csv', index=False)

if 'B' in R:
    Bd = R['B']; Bd['nn'] = Bd.n.astype(str)
    t = Bd.groupby(['nn', 'method', 'hier']).apply(lambda g: pd.Series(dict(top1=fmt(g.top1), cat_acc=fmt(g.cat_acc) if g.cat_acc.notna().any() else '', graceful=fmt(g.graceful) if g.graceful.notna().any() else '', auroc=fmt(g.auroc, False)))).reset_index()
    t.to_csv(f'{TAB}/B_taxonomy.csv', index=False); open(f'{TAB}/B_taxonomy.md', 'w').write(t.to_markdown(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); order = ['curated', 'cluster5', 'cluster13', 'cluster25', 'random13']
    for a, n in zip(ax, ('10', 'all')):
        g = Bd[(Bd.nn == n)]; w = 0.25
        fl = g[g.method == 'flat_lr'].top1; a.axhline(fl.mean() * 100, color=COL['flat_lr'], ls='--', label='flat_lr')
        for j, m in enumerate(('hier_hard_lr', 'hier_soft_lr', 'hier_knn')):
            mus = []; err = []
            for h in order:
                mm, lo, hi = boot(g[(g.method == m) & (g.hier == h)].top1); mus.append(mm * 100); err.append([(mm - lo) * 100, (hi - mm) * 100])
            a.bar(np.arange(len(order)) + (j - 1) * w, mus, w, yerr=np.array(err).T, color=COL[m], label=m, capsize=2)
        a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=20); a.set_title(f'Banking77, {n} examples/entry'); a.set_ylabel('top-1 accuracy (%)')
        lo_ = min(fl.mean() * 100, g[g.method != 'flat_lr'].top1.mean() * 100) - 25; a.set_ylim(max(lo_, 0), 100); a.grid(alpha=.3, axis='y')
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f'{FIG}/fig7_taxonomy_quality.png', dpi=160); plt.close(fig)
    g = Bd[Bd.nn == 'all']; w = g[g.method == 'hier_hard_lr'].pivot_table(index='seed', columns='hier', values='top1'); fl = g[g.method == 'flat_lr'].set_index('seed').top1
    d_ca = w.curated - w.cluster13; d_cr = w.cluster13 - w.random13; d_rf = fl - w.random13
    H['H4'] = dict(claim='hier_hard_lr, Banking77, all data: curated >= cluster13 > random13; random13 is >=3 pts below flat_lr', result=dict(curated_minus_cluster13=[round(x * 100, 2) for x in boot(d_ca)], cluster13_minus_random=[round(x * 100, 2) for x in boot(d_cr)], flat_minus_random=[round(x * 100, 2) for x in boot(d_rf)]),
                   supported=bool(boot(d_ca)[1] >= 0 and boot(d_cr)[1] > 0 and boot(d_rf)[1] >= .03), p=max(pboot(d_ca, 0, '>'), pboot(d_cr, 0, '>'), pboot(d_rf, .03, '>')))
    # also report curated vs cluster point estimate honestly if curated worse
if 'C' in R:
    C = R['C']; C['nn'] = C.n.astype(str)
    t = C.groupby(['nn', 'method', 'p']).top1.apply(fmt).reset_index(); t.to_csv(f'{TAB}/C_misplacement.csv', index=False); open(f'{TAB}/C_misplacement.md', 'w').write(t.to_markdown(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, n in zip(ax, ('10', 'all')):
        g = C[C.nn == n]; fl = g[g.method == 'flat_lr'].top1; a.axhline(fl.mean() * 100, color=COL['flat_lr'], ls='--', label='flat_lr')
        for m in ('hier_hard_lr', 'hier_soft_lr', 'hier_knn'):
            gm = g[g.method == m]; ps = sorted(gm.p.unique()); mu = []; lo = []; hi = []
            for p in ps: x = boot(gm[gm.p == p].top1); mu.append(x[0] * 100); lo.append(x[1] * 100); hi.append(x[2] * 100)
            a.plot(np.array(ps) * 100, mu, '-o', color=COL[m], label=m); a.fill_between(np.array(ps) * 100, lo, hi, color=COL[m], alpha=.15)
        a.set_xlabel('% of entries filed under a wrong category'); a.set_ylabel('top-1 accuracy (%)'); a.set_title(f'Banking77, {n} examples/entry'); a.grid(alpha=.3)
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f'{FIG}/fig8_misplacement.png', dpi=160); plt.close(fig)
    g = C[(C.nn == 'all')]; fl = g[g.method == 'flat_lr'].set_index('seed').top1; hh = g[(g.method == 'hier_hard_lr') & (g.p == .2)].set_index('seed').top1; h0 = g[(g.method == 'hier_hard_lr') & (g.p == 0)].set_index('seed').top1
    means = g[g.method == 'hier_hard_lr'].groupby('p').top1.mean(); mono = bool((np.diff(means.values) < 0).all())
    d = hh - fl; res = dict(hard_p20_minus_flat=[round(x * 100, 2) for x in boot(d)], hard_p20_minus_p0=[round(x * 100, 2) for x in boot(hh - h0)], monotone_decreasing=mono)
    first = next((p for p in sorted(g.p.unique()) if (g[(g.method == 'hier_hard_lr') & (g.p == p)].set_index('seed').top1 - fl).mean() < 0), None)
    H['H5'] = dict(claim='hier_hard_lr (all data) falls with misplacement and is below flat_lr at <=20% misplacement', result=dict(res, first_p_below_flat=first), supported=bool(mono and boot(d)[2] < 0), p=pboot(d, 0, '<'))
if 'D' in R:
    D = R['D']; D['nn'] = D.n.astype(str)
    t = D.groupby(['nn', 'method']).apply(lambda g: pd.Series(dict(acc_new=fmt(g.acc_new), acc_old=fmt(g.acc_old), index_time_s=f'{g.index_time.mean():.3f}', retrain_time_s=f'{g.retrain_time.mean():.3f}'))).reset_index()
    t.to_csv(f'{TAB}/D_maintenance.csv', index=False); open(f'{TAB}/D_maintenance.md', 'w').write(t.to_markdown(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); ms = ['flat_knn', 'flat_cent', 'flat_knn_refit', 'flat_cent_refit', 'flat_lr_retrained', 'flat_lr_stale']
    for j, m in enumerate(ms):
        mu = [D[(D.nn == k) & (D.method == m)].acc_new.mean() * 100 for k in ('1', '5', '10')]; ax[0].bar(np.arange(3) + (j - 2.5) * .14, mu, .14, label=m)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['1', '5', '10']); ax[0].set_xlabel('examples per new entry'); ax[0].set_ylabel('accuracy on 10 newly added entries (%)'); ax[0].legend(fontsize=8)
    it = [D[(D.nn == k) & (D.method == 'flat_knn')].index_time.mean() for k in ('1', '5', '10')]; rt = [D[(D.nn == k) & (D.method == 'flat_knn')].retrain_time.mean() for k in ('1', '5', '10')]
    ax[1].bar(np.arange(3) - .15, it, .3, label='index (kNN/centroid)'); ax[1].bar(np.arange(3) + .15, rt, .3, label='retrain flat_lr'); ax[1].set_yscale('log'); ax[1].set_xticks(range(3)); ax[1].set_xticklabels(['1', '5', '10']); ax[1].set_ylabel('seconds (log)'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f'{FIG}/fig9_maintenance.png', dpi=160); plt.close(fig)
    g = D[D.nn == '5']; res = {}; ok = True; ps = []
    for m in ('flat_knn', 'flat_cent'):
        x = g[g.method == m].acc_new; res[m] = [round(v * 100, 2) for v in boot(x)]; ok &= boot(x)[1] >= .70; ps.append(pboot(x, .70, '>'))
    ratio = (g[g.method == 'flat_knn'].retrain_time / g[g.method == 'flat_knn'].index_time); res['retrain_over_index_time'] = [round(v, 1) for v in boot(ratio)]; ok &= boot(ratio)[1] >= 10; ps.append(pboot(ratio, 10, '>'))
    for m in ('flat_knn_refit', 'flat_cent_refit'):
        if (g.method == m).any(): res[m + ' (post-hoc)'] = [round(v * 100, 2) for v in boot(g[g.method == m].acc_new)]
    H['H8'] = dict(claim='5 examples/new entry: kNN and centroid >=70% on new entries without retraining; retraining flat_lr >=10x slower than indexing', result=res, supported=bool(ok), p=max(ps))

# ------------------------------------------------------------ Holm + report
ks = [k for k in sorted(H)]; ps = np.array([H[k]['p'] for k in ks]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for r, i in enumerate(order): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
for k, a in zip(ks, adj): H[k]['p_holm'] = float(a); H[k]['supported_after_holm'] = bool(H[k]['supported'] and a < 0.05)
json.dump(H, open(f'{OUT}/hypotheses.json', 'w'), indent=1, default=float)
with open(f'{OUT}/hypotheses.md', 'w') as f:
    f.write('| # | claim (pre-registered) | key numbers (mean [95% CI], points unless noted) | criterion met | Holm-adj. p |\n|---|---|---|---|---|\n')
    for k in ks: f.write(f"| {k} | {H[k]['claim']} | `{json.dumps(H[k]['result'])}` | {'yes' if H[k]['supported_after_holm'] else 'NO'} | {H[k]['p_holm']:.4f} |\n")
print(open(f'{OUT}/hypotheses.md').read())

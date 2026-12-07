"""Part E analysis -> tables, figures, hypotheses_E.json/md. Usage: python analyze_chunk.py [OUT_DIR]"""
import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[1] if len(sys.argv) > 1 else HERE + '/out'
FIG, TAB = f'{OUT}/figs', f'{OUT}/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
R = pd.read_csv(f'{OUT}/results_E.csv'); rng = np.random.default_rng(7); B = 4000; PRIM = 'bm25_newmm'
def boot(x):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
def pb(x, thr, side):
    x = np.asarray(x, float); m = x[rng.integers(0, len(x), (B, len(x)))].mean(1); return (np.mean(m <= thr) if side == '>' else np.mean(m >= thr)) + 1 / B
def vec(ret, ch, col): return R[(R.retriever == ret) & (R.chunker == ch)].sort_values('qid')[col].values
def d(ret, a, b, col): return vec(ret, a, col) - vec(ret, b, col)
def f(x): m, a, b = boot(x); return [round(m, 4), round(a, 4), round(b, 4)]

# main table
T = R.groupby(['retriever', 'chunker']).agg(r1=('r1', 'mean'), r3=('r3', 'mean'), r5=('r5', 'mean'), r10=('r10', 'mean'), mrr10=('rr', 'mean'), cost5_chars=('cost5', 'mean')).round(4).reset_index()
st = pd.read_csv(f'{OUT}/E_corpus_stats.csv'); T = T.merge(st, on='chunker', how='left'); T.to_csv(f'{TAB}/E_main.csv', index=False)
open(f'{TAB}/E_main.md', 'w').write(T.to_markdown(index=False))
for ret in T.retriever.unique(): open(f'{TAB}/E_main_{ret}.md', 'w').write(T[T.retriever == ret].drop(columns='retriever').to_markdown(index=False))
# per-law (primary retriever)
P = R[R.retriever == PRIM].groupby(['law', 'chunker']).rr.mean().unstack().round(3); P.to_csv(f'{TAB}/E_per_law_mrr.csv'); open(f'{TAB}/E_per_law_mrr.md', 'w').write(P.to_markdown())
# CI table for primary retriever
rows = []
for ch in R[R.retriever == PRIM].chunker.unique():
    rows.append(dict(chunker=ch, MRR10=f(vec(PRIM, ch, 'rr')), R5=f(vec(PRIM, ch, 'r5')), R1=f(vec(PRIM, ch, 'r1')), cost5=round(vec(PRIM, ch, 'cost5').mean())))
pd.DataFrame(rows).to_csv(f'{TAB}/E_primary_ci.csv', index=False)

H = {}
fixed = ['fix200', 'fix500', 'fix1000', 'fix2000']; best = max(fixed, key=lambda c: vec(PRIM, c, 'rr').mean())
x = d(PRIM, 'sec', best, 'rr'); H['E1'] = dict(claim=f'sec beats best no-overlap fixed window ({best}) by >=0.03 MRR@10', result=dict(diff=f(x)), supported=bool(boot(x)[1] >= .03), p=pb(x, .03, '>'))
x = d(PRIM, 'fix500', 'fix200', 'r5'); H['E2'] = dict(claim='Recall@5 fix500 > fix200', result=dict(diff=f(x)), supported=bool(boot(x)[1] > 0), p=pb(x, 0, '>'))
x = d(PRIM, 'sec', 'sec_plain', 'rr'); H['E3'] = dict(claim='header helps: sec - sec_plain >= 0.02 MRR@10', result=dict(diff=f(x)), supported=bool(boot(x)[1] >= .02), p=pb(x, .02, '>'))
x = d(PRIM, 'parent_child', 'sec', 'rr'); H['E4'] = dict(claim='parent_child not worse than sec by more than 0.02 MRR@10', result=dict(diff=f(x)), supported=bool(boot(x)[1] > -.02), p=pb(x, -.02, '>'))
a = vec(PRIM, 'sec', 'rr') - vec('bm25_c3', 'sec', 'rr'); b1 = vec(PRIM, 'sec', 'rr') - vec('bm25_ws', 'sec', 'rr'); b2 = vec('bm25_c3', 'sec', 'rr') - vec('bm25_ws', 'sec', 'rr')
ok = boot(a)[1] > -.03 and boot(a)[2] < .03 and boot(b1)[1] >= .10 and boot(b2)[1] >= .10
H['E5'] = dict(claim='newmm and char3 within 0.03 MRR@10 of each other; both >=0.10 above whitespace (sec)', result=dict(newmm_minus_c3=f(a), newmm_minus_ws=f(b1), c3_minus_ws=f(b2)), supported=bool(ok),
               p=max(pb(a, .03, '<'), pb(-a, .03, '<'), pb(b1, .10, '>'), pb(b2, .10, '>')))
x = d(PRIM, 'fix500_ov', 'fix500', 'r5'); H['E6'] = dict(claim='20% overlap changes Recall@5 by less than 0.02 (fix500)', result=dict(diff=f(x)), supported=bool(boot(x)[1] > -.02 and boot(x)[2] < .02), p=max(pb(x, .02, '<'), pb(-x, .02, '<')))
c = d(PRIM, 'sec', 'fix1000', 'cost5'); r5 = d(PRIM, 'sec', 'fix1000', 'r5')
H['E7'] = dict(claim='sec uses fewer context chars@5 than fix1000 and Recall@5 no more than 0.02 below', result=dict(cost_diff_chars=f(c), r5_diff=f(r5)), supported=bool(boot(c)[2] < 0 and boot(r5)[1] > -.02), p=max(pb(c, 0, '<'), pb(r5, -.02, '>')))
x = d(PRIM, 'hier_route', 'sec', 'r5'); lh = vec(PRIM, 'hier_route', 'law_hit3')
H['E8'] = dict(claim='hier_route Recall@5 within 0.03 of flat sec; law Hit@3 >= 0.90', result=dict(r5_diff=f(x), law_hit3=f(lh)), supported=bool(boot(x)[1] > -.03 and boot(x)[2] < .03 and boot(lh)[1] >= .90), p=max(pb(x, .03, '<'), pb(-x, .03, '<'), pb(lh, .90, '>')))
ks = sorted(H); ps = np.array([H[k]['p'] for k in ks]); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
for k, a_ in zip(ks, adj): H[k]['p_holm'] = float(a_); H[k]['supported_after_holm'] = bool(H[k]['supported'] and a_ < .05)
json.dump(H, open(f'{OUT}/hypotheses_E.json', 'w'), indent=1, default=float)
with open(f'{OUT}/hypotheses_E.md', 'w') as fh:
    fh.write('| # | claim (pre-registered) | numbers [mean, 95% CI] | criterion met | Holm-adj. p |\n|---|---|---|---|---|\n')
    for k in ks: fh.write(f"| {k} | {H[k]['claim']} | `{json.dumps(H[k]['result'])}` | {'yes' if H[k]['supported_after_holm'] else 'NO'} | {H[k]['p_holm']:.4f} |\n")
print(open(f'{OUT}/hypotheses_E.md').read())

# figures
order = ['fix200', 'fix500', 'fix500_ov', 'fix1000', 'fix2000', 'pack500', 'pack1000', 'sec_plain', 'sec', 'para', 'parent_child', 'hier_route']
rets = ['bm25_newmm', 'bm25_c3', 'tfidf_c24', 'bm25_ws']; col = {'bm25_newmm': '#1f77b4', 'bm25_c3': '#2ca02c', 'tfidf_c24': '#9467bd', 'bm25_ws': '#d62728'}
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for j, r in enumerate(rets):
    for a_, met, lab in zip(ax, ['rr', 'r5'], ['MRR@10', 'Recall@5']):
        v = [R[(R.retriever == r) & (R.chunker == c)][met].mean() for c in order]; a_.bar(np.arange(len(order)) + (j - 1.5) * .2, v, .2, color=col[r], label=r); a_.set_ylabel(lab)
for a_ in ax: a_.set_xticks(range(len(order))); a_.set_xticklabels(order, rotation=40, ha='right'); a_.grid(alpha=.3, axis='y')
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f'{FIG}/fig10_chunking_retrieval.png', dpi=160); plt.close(fig)
fig, a_ = plt.subplots(figsize=(6.5, 4.6))
for c in order:
    x_ = R[(R.retriever == PRIM) & (R.chunker == c)]; a_.scatter(x_.cost5.mean(), x_.r5.mean(), s=50); a_.annotate(c, (x_.cost5.mean(), x_.r5.mean()), fontsize=7, xytext=(3, 3), textcoords='offset points')
a_.set_xscale('log'); a_.set_xlabel('context characters in top-5 chunks (log)'); a_.set_ylabel('Recall@5'); a_.set_title('Accuracy vs context cost (BM25-newmm)'); a_.grid(alpha=.3); fig.tight_layout(); fig.savefig(f'{FIG}/fig11_recall_vs_cost.png', dpi=160); plt.close(fig)
laws = P.index.tolist(); fig, a_ = plt.subplots(figsize=(10, 4.2)); cs = ['fix500', 'sec', 'parent_child', 'hier_route']
for j, c in enumerate(cs): a_.bar(np.arange(len(laws)) + (j - 1.5) * .2, P[c].values, .2, label=c)
a_.set_xticks(range(len(laws))); a_.set_xticklabels([l.replace('พระราชบัญญัติ', 'พ.ร.บ.')[:22] for l in laws], rotation=30, ha='right', fontsize=7); a_.set_ylabel('MRR@10'); a_.legend(fontsize=8); a_.grid(alpha=.3, axis='y'); fig.tight_layout(); fig.savefig(f'{FIG}/fig12_per_law.png', dpi=160); plt.close(fig)

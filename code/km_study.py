"""KM-structure study. Usage: python km_study.py PART SEEDS [OUT_DIR]   (PART in A,B,C,D)
Resumable: rows are appended to OUT_DIR/results_<PART>.csv; finished keys are skipped."""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OOS_SHARE, LAMS, NCAL, CAP = 0.15, (1, 3, 10), 500, 100

# ---------------------------------------------------------------- data
def load(ds):
    """returns dict(train=(texts, intents), test=(texts, intents), oos=texts or None, cat={intent: category})"""
    if ds == 'b77':
        tr = pd.read_csv(f'{HERE}/b77_train.csv'); te = pd.read_csv(f'{HERE}/b77_test.csv')
        tax = json.load(open(f'{HERE}/taxonomy_b77.json'))
        cat = {i: c for c, L in tax.items() for i in L}
        return dict(train=(tr.text.values, tr.category.values), test=(te.text.values, te.category.values), oos=None, cat=cat, cap=None, g=10)
    if ds == 'clinc':
        j = json.load(open(f'{HERE}/clinc.json')); dom = json.load(open(f'{HERE}/clinc_domains.json'))
        cat = {i: d for d, L in dom.items() for i in L}
        f = lambda k: (np.array([x[0] for x in j[k]]), np.array([x[1] for x in j[k]]))
        return dict(train=f('train'), test=f('test'), oos=f('oos_test')[0], cat=cat, cap=CAP, g=0)
    if ds == 'hwu':
        d = pd.read_csv(f'{HERE}/hwu.csv', sep=';').dropna(subset=['question', 'intent', 'scenario'])
        d['lab'] = d.scenario + '_' + d.intent
        rng = np.random.default_rng(0); m = rng.random(len(d)) < 0.8
        cat = dict(zip(d.lab, d.scenario))
        return dict(train=(d.question.values[m], d.lab.values[m]), test=(d.question.values[~m], d.lab.values[~m]), oos=None, cat=cat, cap=CAP, g=8)
    raise ValueError(ds)

_cache = {}
def get(ds):
    if ds not in _cache: _cache[ds] = load(ds)
    return _cache[ds]

# ---------------------------------------------------------------- features / models
def featurize(km_texts):
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(km_texts)
    cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True, min_df=1).fit(km_texts)
    return lambda t: normalize(hstack([wv.transform(t), cv.transform(t)]).tocsr())

def sgd(X, y, seed):
    if len(set(y)) == 1: return None
    return SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=40, tol=None, random_state=seed).fit(X, y)

def proba(clf, X, classes):
    """probabilities over `classes` (list), handles degenerate single-class model"""
    if clf is None: return np.ones((X.shape[0], 1))
    return clf.predict_proba(X)

class KM:
    """Knowledge base: example questions per entry (intent) + a category per entry."""
    def __init__(self, texts, intents, cat_of, seed, feat=None):
        self.entries = sorted(set(intents)); self.eid = {e: i for i, e in enumerate(self.entries)}
        self.feat = feat or featurize(texts)
        self.X = self.feat(texts); self.y = np.array([self.eid[i] for i in intents]); self.seed = seed
        self.cat_of = cat_of  # dict entry -> category (may be edited by caller)
        self._build_index()
    def _build_index(self):
        t = time.time(); K = len(self.entries)
        self.order = np.argsort(self.y, kind='stable'); self.ys = self.y[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.ys)) + 1]
        self.Xs = self.X[self.order].T.tocsr().T.tocsr() if False else self.X[self.order]
        C = np.vstack([np.asarray(self.Xs[s:e].mean(0)) for s, e in zip(self.starts, list(self.starts[1:]) + [len(self.ys)])])
        self.C = normalize(C); self.index_time = time.time() - t
    # --- scoring matrices (nq x K), argmax = prediction
    def knn(self, Xq):
        out = np.empty((Xq.shape[0], len(self.entries)), np.float32)
        for a in range(0, Xq.shape[0], 1500):
            S = (Xq[a:a + 1500] @ self.Xs.T).toarray().astype(np.float32)
            out[a:a + 1500] = np.maximum.reduceat(S, self.starts, axis=1)
        return out
    def cent(self, Xq): return np.asarray(Xq @ self.C.T)
    def fit_lr(self):
        t = time.time(); self.lr = SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=40, tol=None, random_state=self.seed).fit(self.X, self.y)
        self.lr_time = time.time() - t
    def lr_scores(self, Xq): return self.lr.predict_proba(Xq)
    def fit_hier(self):
        cats = sorted(set(self.cat_of[e] for e in self.entries)); self.cats = cats; cid = {c: i for i, c in enumerate(cats)}
        self.ecat = np.array([cid[self.cat_of[e]] for e in self.entries]); yc = self.ecat[self.y]
        self.clf_c = sgd(self.X, yc, self.seed); self.sub = {}
        for c in range(len(cats)):
            ents = np.flatnonzero(self.ecat == c); m = np.isin(self.y, ents)
            self.sub[c] = (ents, sgd(self.X[m], self.y[m], self.seed))
        # category centroids for hier_knn
        Cc = np.vstack([np.asarray(self.X[np.isin(self.y, np.flatnonzero(self.ecat == c))].mean(0)) for c in range(len(cats))])
        self.Ccat = normalize(Cc)
    def hier_scores(self, Xq):
        """returns (soft, hard) score matrices"""
        n = Xq.shape[0]; K = len(self.entries)
        pc = self.clf_c.predict_proba(Xq) if self.clf_c is not None else np.ones((n, 1))
        soft = np.zeros((n, K), np.float32)
        for c, (ents, clf) in self.sub.items():
            pi = clf.predict_proba(Xq) if clf is not None else np.ones((n, 1))
            soft[:, ents] = pc[:, [c]] * pi
        cstar = pc.argmax(1); hard = np.where(self.ecat[None, :] == cstar[:, None], soft, -1.0).astype(np.float32)
        return soft, hard
    def hier_knn(self, Xq, S_knn):
        cstar = np.asarray(Xq @ self.Ccat.T).argmax(1)
        return np.where(self.ecat[None, :] == cstar[:, None], S_knn, -1.0).astype(np.float32)

def method_scores(km, Xq, methods):
    out = {}; S_knn = None
    if any(m in methods for m in ('flat_knn', 'hier_knn')): S_knn = km.knn(Xq)
    if 'flat_knn' in methods: out['flat_knn'] = S_knn
    if 'flat_cent' in methods: out['flat_cent'] = km.cent(Xq)
    if 'flat_lr' in methods: out['flat_lr'] = km.lr_scores(Xq)
    if any(m in methods for m in ('hier_hard_lr', 'hier_soft_lr')):
        soft, hard = km.hier_scores(Xq)
        if 'hier_soft_lr' in methods: out['hier_soft_lr'] = soft
        if 'hier_hard_lr' in methods: out['hier_hard_lr'] = hard
    if 'hier_knn' in methods: out['hier_knn'] = km.hier_knn(Xq, S_knn)
    return out

# ---------------------------------------------------------------- evaluation
def evaluate(km, Xcal, Xin, yin, Xoos, methods, true_cat=None):
    """yin: entry ids of in-scope test queries. true_cat: dict entry->category used to judge category correctness."""
    _tc = sorted(set(true_cat.values())) if true_cat is not None else None   # fixed: index in the reference taxonomy, independent of the hierarchy under test
    cat_ids = np.array([_tc.index(true_cat[e]) for e in km.entries]) if true_cat is not None else None
    Mc, Mi = method_scores(km, Xcal, methods), method_scores(km, Xin, methods)
    Mo = method_scores(km, Xoos, methods) if Xoos is not None else None
    rows = {}
    for m in methods:
        sc = Mc[m].max(1); tau = np.quantile(sc, 0.10)
        Ii, Io = Mi[m], (Mo[m] if Mo else None)
        pred = Ii.argmax(1); ok = pred == yin; s_in = Ii.max(1)
        top3 = np.argsort(-Ii, 1)[:, :3]; in3 = (top3 == yin[:, None]).any(1)
        r = dict(top1=ok.mean(), top3=in3.mean())
        if cat_ids is not None:
            cok = cat_ids[pred] == cat_ids[yin]; r['cat_acc'] = cok.mean(); r['graceful'] = cok[~ok].mean() if (~ok).any() else np.nan
        acc_in = s_in >= tau
        r['coverage_in'] = acc_in.mean(); r['sel_acc'] = ok[acc_in].mean() if acc_in.any() else np.nan
        if Io is not None:
            s_o = Io.max(1); acc_o = s_o >= tau
            r['auroc'] = roc_auc_score(np.r_[np.ones(len(s_in)), np.zeros(len(s_o))], np.r_[s_in, s_o]); r['oos_accept'] = acc_o.mean()
            for lam in LAMS:
                u_in_abs = np.where(acc_in, np.where(ok, 1, -lam), 0.0).mean()
                u_in_menu = np.where(acc_in, np.where(ok, 1, -lam), 0.5 * in3).mean()
                u_o = np.where(acc_o, -lam, 0.0).mean()
                r[f'util_abs_l{lam}'] = (1 - OOS_SHARE) * u_in_abs + OOS_SHARE * u_o
                r[f'util_menu_l{lam}'] = (1 - OOS_SHARE) * u_in_menu + OOS_SHARE * u_o
        rows[m] = r
    return rows

# ---------------------------------------------------------------- one draw
def make_draw(ds, n, seed):
    D = get(ds); rng = np.random.default_rng(1000 * seed + 7)
    xtr, ytr = D['train']; xte, yte = D['test']; intents = sorted(set(ytr))
    g = D['g']; withheld = list(rng.choice(intents, g, replace=False)) if g else []
    kept = [i for i in intents if i not in withheld]
    pool = np.flatnonzero(np.isin(ytr, kept)); rng.shuffle(pool)
    cal, rest = pool[:NCAL], pool[NCAL:]
    sel = []
    for i in kept:
        idx = rest[ytr[rest] == i]
        k = n if n != 'all' else (D['cap'] or len(idx))
        sel += list(idx[:k])
    sel = np.array(sel)
    in_mask = np.isin(yte, kept)
    oos_t = xte[np.isin(yte, withheld)] if g else D['oos']
    return dict(D=D, km_x=xtr[sel], km_y=ytr[sel], cal_x=xtr[cal], te_x=xte[in_mask], te_y=yte[in_mask], oos_x=oos_t, kept=kept, rng=rng)

def prep(dr, seed, cat_override=None):
    cat_of = dict(dr['D']['cat']) if cat_override is None else cat_override
    km = KM(dr['km_x'], dr['km_y'], cat_of, seed)
    Xcal, Xin, Xoos = km.feat(dr['cal_x']), km.feat(dr['te_x']), km.feat(dr['oos_x'])
    yin = np.array([km.eid[i] for i in dr['te_y']])
    return km, Xcal, Xin, yin, Xoos

NS = [1, 2, 5, 10, 20, 'all']
ALLM = ['flat_knn', 'flat_cent', 'flat_lr', 'hier_hard_lr', 'hier_soft_lr', 'hier_knn']

def part_A(done, writer, seeds):
    for ds in ['b77', 'clinc', 'hwu']:
        for n in NS:
            for s in range(seeds):
                key = f'A|{ds}|{n}|{s}'
                if key in done: continue
                dr = make_draw(ds, n, s); km, Xcal, Xin, yin, Xoos = prep(dr, s)
                km.fit_lr(); km.fit_hier()
                res = evaluate(km, Xcal, Xin, yin, Xoos, ALLM, true_cat=dr['D']['cat'])
                writer([dict(key=key, part='A', ds=ds, n=str(n), seed=s, method=m, n_km=len(dr['km_x']), **r) for m, r in res.items()])

def hier_variants(km_entries, cat_curated, Xcent, rng):
    """returns dict name -> {entry: category}"""
    ent = list(km_entries); out = {'curated': {e: cat_curated[e] for e in ent}}
    sizes = pd.Series([cat_curated[e] for e in ent]).value_counts()
    # random: same category sizes, random assignment
    perm = rng.permutation(len(ent)); labs = np.repeat(np.arange(len(sizes)), sizes.values)[:len(ent)]
    out['random13'] = {ent[p]: f'r{l}' for p, l in zip(perm, labs)}
    Dm = 1 - Xcent @ Xcent.T; np.fill_diagonal(Dm, 0)
    for K in (5, 13, 25):
        lab = AgglomerativeClustering(n_clusters=K, metric='precomputed', linkage='average').fit_predict(Dm)
        out[f'cluster{K}'] = {e: f'c{l}' for e, l in zip(ent, lab)}
    return out

def part_B(done, writer, seeds):
    ds = 'b77'
    for n in [10, 'all']:
        for s in range(seeds):
            key = f'B|{ds}|{n}|{s}'
            if key in done: continue
            dr = make_draw(ds, n, s); km0, Xcal, Xin, yin, Xoos = prep(dr, s)
            hv = hier_variants(km0.entries, dr['D']['cat'], km0.C.copy() if not hasattr(km0.C, 'toarray') else km0.C.toarray(), np.random.default_rng(s))
            rows = []
            km0.fit_lr(); r0 = evaluate(km0, Xcal, Xin, yin, Xoos, ['flat_lr'])
            rows.append(dict(key=key, part='B', ds=ds, n=str(n), seed=s, method='flat_lr', hier='none', **r0['flat_lr']))
            for name, cmap in hv.items():
                km0.cat_of = cmap; km0.fit_hier()
                r = evaluate(km0, Xcal, Xin, yin, Xoos, ['hier_hard_lr', 'hier_soft_lr', 'hier_knn'], true_cat=dr['D']['cat'])
                for m, v in r.items(): rows.append(dict(key=key, part='B', ds=ds, n=str(n), seed=s, method=m, hier=name, **v))
            writer(rows)

def part_C(done, writer, seeds):
    ds = 'b77'
    for n in [10, 'all']:
        for s in range(seeds):
            key = f'C|{ds}|{n}|{s}'
            if key in done: continue
            dr = make_draw(ds, n, s); km, Xcal, Xin, yin, Xoos = prep(dr, s)
            km.fit_lr(); rows = []; r0 = evaluate(km, Xcal, Xin, yin, Xoos, ['flat_lr'])['flat_lr']
            rows.append(dict(key=key, part='C', ds=ds, n=str(n), seed=s, method='flat_lr', p=0.0, **r0))
            base = {e: dr['D']['cat'][e] for e in km.entries}; cats = sorted(set(base.values()))
            for p in [0, .05, .10, .20, .30, .50]:
                rng = np.random.default_rng(10000 + s); cm = dict(base)
                mv = rng.choice(km.entries, int(round(p * len(km.entries))), replace=False)
                for e in mv: cm[e] = rng.choice([c for c in cats if c != base[e]])
                km.cat_of = cm; km.fit_hier()
                r = evaluate(km, Xcal, Xin, yin, Xoos, ['hier_hard_lr', 'hier_soft_lr', 'hier_knn'])
                for m, v in r.items(): rows.append(dict(key=key, part='C', ds=ds, n=str(n), seed=s, method=m, p=p, **v))
            writer(rows)

def part_D(done, writer, seeds):
    ds = 'b77'; D = get(ds); xtr, ytr = D['train']; xte, yte = D['test']; intents = sorted(set(ytr))
    for k in (1, 5, 10):
        for s in range(seeds):
            key = f'D|{ds}|{k}|{s}'
            if key in done: continue
            rng = np.random.default_rng(500 + s); new = list(rng.choice(intents, 10, replace=False)); old = [i for i in intents if i not in new]
            mo = np.flatnonzero(np.isin(ytr, old)); km = KM(xtr[mo], ytr[mo], dict(D['cat']), s)
            km.fit_lr()
            # add new entries
            ne_x, ne_y = [], []
            for i in new:
                idx = np.flatnonzero(ytr == i); sel = rng.choice(idx, k, replace=False); ne_x += list(xtr[sel]); ne_y += [i] * k
            t = time.time()
            all_x = np.r_[xtr[mo], np.array(ne_x)]; all_y = np.r_[ytr[mo], np.array(ne_y)]
            km2 = KM(all_x, all_y, dict(D['cat']), s, feat=km.feat)      # same vectorizer, i.e. no refit: pure indexing
            index_time = time.time() - t
            km2.fit_lr(); retrain_time = km2.lr_time
            te_new = np.isin(yte, new); te_old = np.isin(yte, old)
            Xn, Xo = km2.feat(xte[te_new]), km2.feat(xte[te_old]); yn = np.array([km2.eid[i] for i in yte[te_new]]); yo = np.array([km2.eid[i] for i in yte[te_old]])
            rows = []
            for m, fn in [('flat_knn', km2.knn), ('flat_cent', km2.cent), ('flat_lr_retrained', km2.lr_scores)]:
                rows.append(dict(key=key, part='D', ds=ds, n=str(k), seed=s, method=m, acc_new=(fn(Xn).argmax(1) == yn).mean(), acc_old=(fn(Xo).argmax(1) == yo).mean(),
                                 index_time=index_time, retrain_time=retrain_time))
            # POST-HOC variant (added after a smoke test showed the frozen vocabulary hurts new entries): refit TF-IDF on the enlarged KM
            t = time.time(); km3 = KM(all_x, all_y, dict(D['cat']), s); index_refit = time.time() - t
            Xn3, Xo3 = km3.feat(xte[te_new]), km3.feat(xte[te_old]); yn3 = np.array([km3.eid[i] for i in yte[te_new]]); yo3 = np.array([km3.eid[i] for i in yte[te_old]])
            for m, fn in [('flat_knn_refit', km3.knn), ('flat_cent_refit', km3.cent)]:
                rows.append(dict(key=key, part='D', ds=ds, n=str(k), seed=s, method=m, acc_new=(fn(Xn3).argmax(1) == yn3).mean(), acc_old=(fn(Xo3).argmax(1) == yo3).mean(),
                                 index_time=index_refit, retrain_time=retrain_time))
            # stale LR (not retrained): cannot output new entries -> accuracy on new = 0 by construction
            Xo1 = km.feat(xte[te_old]); yo1 = np.array([km.eid[i] for i in yte[te_old]])
            rows.append(dict(key=key, part='D', ds=ds, n=str(k), seed=s, method='flat_lr_stale', acc_new=0.0, acc_old=(km.lr_scores(Xo1).argmax(1) == yo1).mean(), index_time=0.0, retrain_time=0.0))
            writer(rows)

if __name__ == '__main__':
    part, seeds = sys.argv[1], int(sys.argv[2]); out = sys.argv[3] if len(sys.argv) > 3 else HERE + '/out'
    os.makedirs(out, exist_ok=True); path = f'{out}/results_{part}.csv'
    done = set(pd.read_csv(path).key) if os.path.exists(path) else set(); t0 = time.time()
    def writer(rows):
        df = pd.DataFrame(rows); df.to_csv(path, mode='a', header=not os.path.exists(path), index=False)
        print(rows[0]['key'], round(time.time() - t0), flush=True)
    {'A': part_A, 'B': part_B, 'C': part_C, 'D': part_D}[part](done, writer, seeds)
    print('done', part)

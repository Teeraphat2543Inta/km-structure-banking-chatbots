"""Thai (machine-translated Banking77 subset) + identical English items. Usage: python km_thai.py SEEDS [OUT_DIR]
Rows: lang in {en, th_char, th_newmm}. Same protocol as Part A, small-KM regime (n examples per entry in {1,2,4}); 2 pool examples/entry are held out for calibration."""
import sys, os, json, time, numpy as np, pandas as pd
import km_study as K
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from scipy.sparse import hstack
HERE = os.path.dirname(os.path.abspath(__file__))
from pythainlp.tokenize import word_tokenize

def feat_th(tok):
    def fz(texts):
        T = [' '.join(word_tokenize(t, engine='newmm')) for t in texts] if tok else list(texts)
        parts = [TfidfVectorizer(analyzer='char', ngram_range=(1, 4), sublinear_tf=True).fit(T)]
        if tok: parts.append(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r'\S+').fit(T))
        cache = {}
        def f(x):
            X = [p.transform([' '.join(word_tokenize(t, engine='newmm')) for t in x] if tok else list(x)) for p in parts]
            return normalize(hstack(X).tocsr())
        return f
    return fz

def run(seeds, out):
    d = pd.read_csv(f'{HERE}/b77_thai.csv'); tax = json.load(open(f'{HERE}/taxonomy_b77.json')); cat = {i: c for c, L in tax.items() for i in L}
    intents = sorted(d.intent.unique()); path = f'{out}/results_T.csv'
    done = set(pd.read_csv(path).key) if os.path.exists(path) else set(); t0 = time.time()
    for lang, col, fz in [("en", "en", K.featurize), ("th_char", "th", feat_th(False)), ("th_newmm", "th", feat_th(True))]:
        for n in (1, 2, 4):
            for s in range(seeds):
                key = f'T|{lang}|{n}|{s}'
                if key in done: continue
                rng = np.random.default_rng(31 * s + 5); withheld = list(rng.choice(intents, 8, replace=False)); kept = [i for i in intents if i not in withheld]
                kx, ky, cx = [], [], []
                for i in kept:
                    P = d[(d.intent == i) & (d.split == 'pool')][col].values; P = P[rng.permutation(len(P))]
                    cx += list(P[:2]); kx += list(P[2:2 + n]); ky += [i] * len(P[2:2 + n])
                te = d[(d.split == 'test')]
                dr = dict(D=dict(cat=cat), km_x=np.array(kx), km_y=np.array(ky), cal_x=np.array(cx), te_x=te[te.intent.isin(kept)][col].values, te_y=te[te.intent.isin(kept)].intent.values, oos_x=te[te.intent.isin(withheld)][col].values)
                cat_of = dict(cat); km = K.KM(dr['km_x'], dr['km_y'], cat_of, s, feat=fz(list(dr['km_x'])))
                Xcal, Xin, Xoos = km.feat(dr['cal_x']), km.feat(dr['te_x']), km.feat(dr['oos_x']); yin = np.array([km.eid[i] for i in dr['te_y']])
                km.fit_lr(); km.fit_hier(); res = K.evaluate(km, Xcal, Xin, yin, Xoos, K.ALLM, true_cat=cat)
                pd.DataFrame([dict(key=key, part='T', lang=lang, n=n, seed=s, method=m, n_km=len(kx), **r) for m, r in res.items()]).to_csv(path, mode='a', header=not os.path.exists(path), index=False)
                print(key, round(time.time() - t0), flush=True)

if __name__ == '__main__':
    out = sys.argv[2] if len(sys.argv) > 2 else HERE + '/out'; os.makedirs(out, exist_ok=True); run(int(sys.argv[1]), out)

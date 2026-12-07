"""Part E: chunking Thai statute text for retrieval. Usage: python km_chunk.py [OUT_DIR]
Needs chunk/sections.csv (built from chunk/lc_law.txt by prepare_sections(), see fetch_corpus.sh), chunk/questions.tsv, chunk/gold_sections.csv."""
import os, re, sys, time, numpy as np, pandas as pd
from scipy.sparse import csr_matrix, lil_matrix, vstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize
from pythainlp.tokenize import word_tokenize
HERE = os.path.dirname(os.path.abspath(__file__)); CH = f'{HERE}/chunk'

def prepare_sections():
    t = open(f'{CH}/lc_law.txt', encoding='utf8').read()
    L = re.findall(r'<law section=(\S+) law_name=(.*?)> (.*?) </law>', t, flags=re.S)
    pd.DataFrame([dict(sid=i, law=n, sec=s, text=x) for i, (s, n, x) in enumerate(L)]).to_csv(f'{CH}/sections.csv', index=False)

def load():
    if not os.path.exists(f'{CH}/sections.csv'): prepare_sections()
    S = pd.read_csv(f'{CH}/sections.csv', dtype={'sec': str}); G = pd.read_csv(f'{CH}/gold_sections.csv')
    Q = pd.read_csv(f'{CH}/questions.tsv', sep='\t', header=None, names=['qid', 'q']).merge(G[['qid', 'sid']], on='qid')
    return S, Q

def header_split(row):
    m = re.match(r'^\s*' + re.escape(row.law) + r'\s*มาตรา\s*\S+\s*', row.text)
    return (m.group(0).strip(), row.text[m.end():]) if m else ('', row.text)

# ------------------------------------------------------------ chunkers -> list of dict(text, sids)
def ch_sec(S): return [dict(text=r.text, sids=[r.sid]) for r in S.itertuples()]
def ch_sec_plain(S): return [dict(text=header_split(r)[1], sids=[r.sid]) for r in S.itertuples()]
def ch_para(S):
    out = []
    for r in S.itertuples():
        h, body = header_split(r)
        for p in [x.strip() for x in body.split('\n') if x.strip()] or ['']: out.append(dict(text=f'{h} {p}'.strip(), sids=[r.sid]))
    return out
def ch_fixed(S, n, overlap=0.0):
    out = []; step = max(1, int(n * (1 - overlap)))
    for law, g in S.groupby('law', sort=False):
        txt, spans, pos = [], [], 0
        for r in g.itertuples():
            txt.append(r.text); spans.append((pos, pos + len(r.text), r.sid)); pos += len(r.text) + 1
        T = '\n'.join(txt); ends = np.array([s[1] for s in spans]); starts = np.array([s[0] for s in spans]); sidv = np.array([s[2] for s in spans])
        for i in range(0, len(T), step):
            j = min(len(T), i + n); m = (starts < j) & (ends > i)
            out.append(dict(text=T[i:j], sids=list(sidv[m])))
            if j >= len(T): break
    return out
def ch_pack(S, n):
    out = []
    for law, g in S.groupby('law', sort=False):
        cur, sids, ln = [], [], 0
        for r in g.itertuples():
            if cur and ln + len(r.text) > n: out.append(dict(text='\n'.join(cur), sids=sids)); cur, sids, ln = [], [], 0
            cur.append(r.text); sids.append(r.sid); ln += len(r.text) + 1
        if cur: out.append(dict(text='\n'.join(cur), sids=sids))
    return out

# ------------------------------------------------------------ retrievers
_tok_cache = {}
def tok_newmm(t):
    if t not in _tok_cache: _tok_cache[t] = [w for w in word_tokenize(t, engine='newmm') if w.strip()]
    return _tok_cache[t]
def tok_ws(t): return t.split()
def tok_c3(t):
    t = re.sub(r'\s+', '', t); return [t[i:i + 3] for i in range(max(1, len(t) - 2))]
class BM25:
    def __init__(self, texts, tok, k1=1.2, b=0.75):
        self.cv = CountVectorizer(analyzer=tok); X = self.cv.fit_transform(texts).tocsr().astype(np.float32)
        N = X.shape[0]; df = np.asarray((X > 0).sum(0)).ravel(); self.idf = np.log(1 + (N - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(X.sum(1)).ravel(); avg = dl.mean(); X = X.tocoo()
        denom = X.data + k1 * (1 - b + b * dl[X.row] / avg); W = X.data * (k1 + 1) / denom * self.idf[X.col]
        self.W = csr_matrix((W, (X.row, X.col)), shape=X.shape).T.tocsr()   # terms x docs
    def score(self, qs):
        Xq = self.cv.transform(qs); Xq.data[:] = 1; return np.asarray((Xq @ self.W).todense())
class TfidfChar:
    def __init__(self, texts): self.v = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), sublinear_tf=True, min_df=1, dtype=np.float32); self.X = self.v.fit_transform(texts)
    def score(self, qs): return np.asarray((self.v.transform(qs) @ self.X.T).todense())
def make_ret(name, texts):
    return {'bm25_newmm': lambda: BM25(texts, tok_newmm), 'bm25_c3': lambda: BM25(texts, tok_c3), 'bm25_ws': lambda: BM25(texts, tok_ws), 'tfidf_c24': lambda: TfidfChar(texts)}[name]()

# ------------------------------------------------------------ evaluation
def metrics(order_rel, lens_top5):
    rel = order_rel[:10]; hit = np.flatnonzero(rel)
    return dict(r1=float(rel[:1].any()), r3=float(rel[:3].any()), r5=float(rel[:5].any()), r10=float(rel[:10].any()), rr=(1.0 / (hit[0] + 1)) if len(hit) else 0.0, cost5=lens_top5)

def run(out):
    S, Q = load(); law_of = S.set_index('sid').law.to_dict(); sec_len = S.set_index('sid').text.str.len().to_dict()
    qs = Q.q.tolist(); gold = Q.sid.values; path = f'{out}/results_E.csv'; rows = []; t0 = time.time()
    chunkers = {'sec': ch_sec(S), 'sec_plain': ch_sec_plain(S), 'para': ch_para(S), 'fix200': ch_fixed(S, 200), 'fix500': ch_fixed(S, 500), 'fix1000': ch_fixed(S, 1000), 'fix2000': ch_fixed(S, 2000),
                'fix500_ov': ch_fixed(S, 500, 0.2), 'pack500': ch_pack(S, 500), 'pack1000': ch_pack(S, 1000)}
    stats = [dict(chunker=k, n_chunks=len(v), mean_chars=np.mean([len(c['text']) for c in v])) for k, v in chunkers.items()]; pd.DataFrame(stats).to_csv(f'{out}/E_corpus_stats.csv', index=False)
    for rname in ['bm25_newmm', 'bm25_c3', 'bm25_ws', 'tfidf_c24']:
        sec_scores = None
        for cname, C in chunkers.items():
            texts = [c['text'] for c in C]; lens = np.array([len(x) for x in texts]); R = make_ret(rname, texts); Sc = R.score(qs)
            inc = lil_matrix((len(C), len(S)), dtype=bool)
            for i, c in enumerate(C):
                for s in c['sids']: inc[i, s] = True
            inc = inc.tocsc()
            for qi in range(len(qs)):
                relv = inc[:, gold[qi]].toarray().ravel(); top = np.argsort(-Sc[qi], kind='stable')[:10]
                rows.append(dict(qid=int(Q.qid[qi]), law=law_of[gold[qi]], retriever=rname, chunker=cname, **metrics(relv[top], float(lens[top[:5]].sum()))))
            if cname == 'sec': sec_scores = Sc
            if cname == 'para':   # parent-child: best child per section, return section
                par = np.array([c['sids'][0] for c in C]); P = np.full((len(qs), len(S)), -1e9, np.float32)
                for qi in range(len(qs)): np.maximum.at(P[qi], par, Sc[qi])
                for qi in range(len(qs)):
                    top = np.argsort(-P[qi], kind='stable')[:10]
                    rows.append(dict(qid=int(Q.qid[qi]), law=law_of[gold[qi]], retriever=rname, chunker='parent_child', **metrics((top == gold[qi]), float(sum(sec_len[s] for s in top[:5])))))
            print(rname, cname, round(time.time() - t0), flush=True)
        # hierarchical routing on top of sec
        laws = S.law.values; ul = list(dict.fromkeys(laws)); lidx = np.array([ul.index(l) for l in laws])
        for qi in range(len(qs)):
            ls = np.full(len(ul), -1e9); np.maximum.at(ls, lidx, sec_scores[qi]); keep = np.argsort(-ls)[:3]; mask = np.isin(lidx, keep)
            sc = np.where(mask, sec_scores[qi], -1e9); top = np.argsort(-sc, kind='stable')[:10]
            rows.append(dict(qid=int(Q.qid[qi]), law=law_of[gold[qi]], retriever=rname, chunker='hier_route', law_hit3=float(ul.index(law_of[gold[qi]]) in keep), **metrics((top == gold[qi]), float(sum(sec_len[s] for s in top[:5])))))
        pd.DataFrame(rows).to_csv(path, index=False)
    print('done')

if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else HERE + '/out'; os.makedirs(out, exist_ok=True); run(out)

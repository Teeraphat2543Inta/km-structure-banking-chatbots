"""Dense-embedding replication of the study (needs internet for model weights; a GPU makes it fast).
    pip install sentence-transformers scikit-learn pandas numpy scipy pythainlp
    python km_dense.py --model BAAI/bge-m3 --parts A,T --seeds 5 --out out_dense_bge
    python km_dense.py --model intfloat/multilingual-e5-base --parts A,T --seeds 5 --out out_dense_e5
`--stub` replaces the encoder by random hashed vectors (code-path test only; results meaningless).
Writes results_A.csv / results_T.csv in the same schema as the sparse study, so analyze.py can be reused."""
import argparse, os, sys, hashlib, json, time, numpy as np, pandas as pd
import km_study as K
from sklearn.preprocessing import normalize

ap = argparse.ArgumentParser(); ap.add_argument('--model', default='BAAI/bge-m3'); ap.add_argument('--parts', default='A,T'); ap.add_argument('--seeds', type=int, default=5)
ap.add_argument('--out', default='out_dense'); ap.add_argument('--stub', action='store_true'); ap.add_argument('--batch', type=int, default=128); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
CACHE = {}
if a.stub:
    def encode(texts):
        out = []
        for t in texts:
            r = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)); v = r.normal(size=64)
            for w in t.lower().split(): v += np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)).normal(size=64)
            out.append(v)
        return normalize(np.array(out, dtype=np.float32))
else:
    from sentence_transformers import SentenceTransformer
    M = SentenceTransformer(a.model); prefix = 'query: ' if 'e5' in a.model else ''
    def encode(texts):
        miss = [t for t in dict.fromkeys(texts) if t not in CACHE]
        if miss:
            E = M.encode([prefix + t for t in miss], batch_size=a.batch, normalize_embeddings=True, show_progress_bar=False)
            CACHE.update({t: e.astype(np.float32) for t, e in zip(miss, E)})
        return np.vstack([CACHE[t] for t in texts])

class DenseKM(K.KM):
    def knn(self, Xq):
        out = np.empty((Xq.shape[0], len(self.entries)), np.float32)
        for i in range(0, Xq.shape[0], 1500):
            out[i:i + 1500] = np.maximum.reduceat(Xq[i:i + 1500] @ self.Xs.T, self.starts, axis=1)
        return out
K.KM = DenseKM
K.featurize = lambda km_texts: (lambda t: encode(list(t)))
# SGD on dense unit vectors needs a larger step budget than on tf-idf; alpha is kept identical for comparability.

if __name__ == '__main__':
    for part in a.parts.split(','):
        if part == 'A':
            path = f'{a.out}/results_A.csv'; done = set(pd.read_csv(path).key) if os.path.exists(path) else set(); t0 = time.time()
            def writer(rows):
                pd.DataFrame(rows).to_csv(path, mode='a', header=not os.path.exists(path), index=False); print(rows[0]['key'], round(time.time() - t0), flush=True)
            K.part_A(done, writer, a.seeds)
        if part == 'T':
            import km_thai as T
            T.feat_th = lambda tok: (lambda texts: (lambda t: encode(list(t))))
            T.K.featurize = K.featurize; T.run(a.seeds, a.out)

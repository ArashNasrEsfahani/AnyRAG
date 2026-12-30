"""Hybrid search with Qwen3 vectors instead of bge-m3, no reranker, same 144 OLD questions and metric as bake_rerank.py none."""
import sys, numpy as np
from pathlib import Path
import bake_rerank as K, bake_embed as Q
from ragbench.normalize import normalize
QV = {}
def patch(hx):
    d = Q.O/Path(hx.index_dir).name; E = np.concatenate([np.load(f) for f in sorted(d.glob("*.npy"))]).astype(np.float32)
    assert E.shape == (len(hx.chunks), 1024), (E.shape, len(hx.chunks)); E /= np.linalg.norm(E, axis=1, keepdims=True)
    hx.E = E; hx.has_vec = np.ones(len(E), bool); hx.swapped = True
    def qv(text, client=None):
        if text not in QV: QV[text] = Q.emb([Q.INS+normalize(text or "")])[0]
        return QV[text], {"query_embedded": True, "query_embed_tokens": 0}
    hx.query_vector = qv
cfg, cl, qs, get0 = K.setup(); last = {}
def get(q):
    r = get0(q)
    if not getattr(r[2], "swapped", False): patch(r[2])
    return r
if __name__ == "__main__":
    pool = sys.argv[1] if len(sys.argv) > 1 else None      # one collection per process keeps memory low
    K.measure(cfg, cl, [q for q in qs if q[1]["pool_id"] == pool], get, None, "qwen-embed")

import json, glob, numpy as np, requests
z = np.load("../posthoc_2026-11/S9_gpu/align_vectors.npz", allow_pickle=True); ids = [str(x) for x in z["qids"]]; old = z["q_oll"]
Q = {}
for l in open("../datasets_v2/test_freeze/questions/test_v2run_all.jsonl", encoding="utf-8"):
    x = json.loads(l); Q[x["id"]] = x["question_fa"] or x["question_en"]
ids2 = [i for i in ids if i in Q]; print(len(ids), len(ids2), old.shape)
new = np.array([requests.post("http://127.0.0.1:11434/api/embed", json={"model": "bge-m3:latest", "input": [Q[i]], "truncate": True, "options": {"num_ctx": 8192}}, timeout=90).json()["embeddings"][0] for i in ids2])
o = old[[ids.index(i) for i in ids2]].astype(float); o /= np.linalg.norm(o, axis=1, keepdims=True); new /= np.linalg.norm(new, axis=1, keepdims=True)
c = (o*new).sum(1); print("cosine with the old vectors: min %.6f median %.6f" % (c.min(), np.median(c)))
import sys; sys.path.insert(0, "code")
from ragbench.normalize import normalize
lo = [k for k in range(len(c)) if c[k] < .9995]; print("below .9995:", [(ids2[k], round(c[k], 4), normalize(Q[ids2[k]]) == Q[ids2[k]]) for k in lo])
for k in lo:
    e = lambda t: np.array(requests.post("http://127.0.0.1:11434/api/embed", json={"model": "bge-m3:latest", "input": [t]}, timeout=90).json()["embeddings"][0])
    for n, t in (("normalized", normalize(Q[ids2[k]])), ("stripped", Q[ids2[k]].strip()), ("no zwnj", Q[ids2[k]].replace("\u200c", " "))):
        v = e(t); print(ids2[k], n, "%.5f" % (v@o[k]/np.linalg.norm(v)))

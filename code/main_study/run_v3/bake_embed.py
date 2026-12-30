"""Embed the chunks of all six collections online (Qwen3 Embedding 8B, 1024 numbers). Streams; resumable by part file.
bake_embed.py docs | bake_embed.py queries"""
import os, sys, json, time, hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; W = H.parent; os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), V3_STAGE="bakeoff"); sys.path[:0] = [str(H/"code"), str(H)]
import money, requests, anyclient; money.install(); K = anyclient._key(); M = "qwen/qwen3-embedding-8b"; O = H/"bakeoff/embed"; S = requests.Session()
INS = "Instruct: Given a question, retrieve passages that answer the question\nQuery: "      # the format the model card gives for questions
def emb(texts):
    err = None
    for i in range(6):
        try:
            r = S.post("https://openrouter.ai/api/v1/embeddings", json={"model": M, "input": texts, "dimensions": 1024}, headers={"Authorization": "Bearer "+K}, timeout=(15, 120)); d = r.json()
            if r.status_code == 200 and len(d["data"]) == len(texts):
                v = np.zeros((len(texts), 1024), np.float32)
                for x in d["data"]: v[x["index"]] = x["embedding"]
                n = np.linalg.norm(v, axis=1, keepdims=True); assert (n > 0).all(); return v/n
            err = "HTTP %d %s" % (r.status_code, r.text[:200]); print("retry", len(texts), sum(map(len, texts)), err, flush=True)
        except (OSError, ValueError, KeyError) as e: err = repr(e)[:200]
        time.sleep(3*2**i)
    raise RuntimeError(err)
if __name__ == "__main__":
    from ragbench.retrieval.hybrid import index_text
    if sys.argv[1] == "docs":
        def part(a):
            f, t = a
            if not f.exists(): v = emb(t); g = f.with_name(f.name+".tmp"); np.save(open(g, "wb"), v.astype(np.float16)); os.replace(g, f)
        for ix in sys.argv[2:]:
            D = O/Path(ix).name; D.mkdir(exist_ok=True); t0 = time.time(); n = 0
            def parts():
                b = []; i = 0
                for l in open(Path(ix)/"chunks.jsonl", encoding="utf-8"):
                    if l.strip(): b.append(index_text(json.loads(l)) or " ")
                    if len(b) == 16: yield (D/("%05d.npy" % i), b); b = []; i += 1
                if b: yield (D/("%05d.npy" % i), b)
            with ThreadPoolExecutor(16) as ex:
                buf = []
                for a in parts():
                    buf.append(ex.submit(part, a)); n += len(a[1])
                    if len(buf) >= 32: buf.pop(0).result()
                for x in buf: x.result()
            print(Path(ix).name, n, "chunks %.0fs" % (time.time()-t0), flush=True)

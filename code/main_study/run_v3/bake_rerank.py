"""Rerankers on OLD questions (54 dev + 90 test): is every annotated passage of some bundle inside the 6,000-character prompt?
bake_rerank.py cand | run MODEL | bge | report"""
import json, os, sys, time, pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
H = Path(__file__).resolve().parent; W = H.parent; os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), HF_HUB_OFFLINE="1", V3_STAGE="bakeoff"); sys.path[:0] = [str(H/"code"), str(H), str(W/"swap_v3")]
import swap as S
O = H/"bakeoff/rerank"; rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
QF = [W/"datasets_v2/devrun/questions/dev_v2judge_all.jsonl", W/"datasets_v2/test_freeze/questions/test_v2judge_all.jsonl"]
def setup():
    import agent_v3 as A
    from ragbench.config import load_config
    from ragbench.contracts import load_questions
    from ragbench.retrieval.hybrid import HybridIndex
    from ragbench.llm import Ledger, OllamaClient
    cfg = load_config(); cl = OllamaClient(cfg, ledger=Ledger(path=str(O/"ledger.jsonl"))); IX = {}; out = []
    for f in QF:
        raw = {q["id"]: q for q in rd(f)}
        for q in load_questions(f):
            if raw[q.id]["meta"]["v2"]["answerable"]: out.append((q, raw[q.id]))
    def get(q):
        pid = q[1]["pool_id"]; qu = A.make_query(q[0], pid, cfg); cs = A.corpus_set(qu.corpus_set, cfg)
        if qu.corpus_set not in IX: IX[qu.corpus_set] = HybridIndex.load(cs, cfg, client=cl, refresh_vectors=False); assert IX[qu.corpus_set].dense_complete
        return qu, cs, IX[qu.corpus_set]
    return cfg, cl, out, get
def measure(cfg, cl, qs, get, scorer, tag, par=1):
    from ragbench.approaches.hybrid import HybridRetrieval
    done = {r["q"] for r in rd(O/(tag+".jsonl"))} if (O/(tag+".jsonl")).exists() else set()
    for q in qs:
        if q[0].id in done: continue
        qu, cs, hx = get(q); a = HybridRetrieval(cfg, client=cl, flags={"rerank": True} if scorer else {}); a.reranker = scorer; g = {}
        a.generate_answer = lambda query, ev: g.update(t=ev.text) or ""
        with cl.ledger.scope(phase="query", approach="bake", question_id=q[0].id): a._answer(qu, NS(payload=hx, corpus=cs))
        v = q[1]["meta"]["v2"]; have = S.present(S.parse(g["t"]), [{"id": e["id"], "title": e.get("doc_title") or cs.doc(e["doc_id"]).title, "quote": e["quote"]} for e in v["evidence"]])
        best = max(len(set(b) & have)/len(b) for b in v["evidence_bundles"])
        with open(O/(tag+".jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps({"q": q[0].id, "complete": int(S.complete(have, v["evidence_bundles"])), "share": best, "tier": v["tier"], "pool": q[1]["pool_id"], "ms": getattr(scorer, "last", None)})+"\n")
class Api:
    device = "api"; fp16 = None; fallback = None; model_name = None
    def __init__(s, m):
        import money, requests, anyclient; money.install(); s.m = m; s.s = requests.Session(); s.k = anyclient._key(); s.model_name = m
    def load(s): return s
    def score(s, q, texts):
        t = time.time()
        for i in range(6):
            try:
                r = s.s.post("https://openrouter.ai/api/v1/rerank", json={"model": s.m, "query": q, "documents": list(texts), "top_n": len(texts)}, headers={"Authorization": "Bearer "+s.k}, timeout=(15, 90)); d = r.json()
                if r.status_code == 200 and len(d["results"]) == len(texts): break
                err = "HTTP %d %s" % (r.status_code, r.text[:200])
            except (OSError, ValueError) as e: err = repr(e)[:200]
            time.sleep(3*2**i)
        else: raise RuntimeError(err)
        o = [0.0]*len(texts)
        for x in d["results"]: o[x["index"]] = x["relevance_score"]
        s.last = round(1000*(time.time()-t)); return o, {"model": s.m, "device": "api", "n": len(texts), "ms": s.last}
if __name__ == "__main__":
    c = sys.argv[1]
    if c != "report":
        cfg, cl, qs, get = setup()
        if c == "none": measure(cfg, cl, qs, get, None, "none")
        elif c == "bge":
            from ragbench.retrieval import rerank as R; import cool
            rr = R.CrossEncoderReranker(model=str(Path.home()/".anyrag_v3/reranker")).load(); assert rr.device == "cuda"; measure(cfg, cl, qs, get, cool.guard(rr), "bge")
        else:                                    # several models in one process: one copy of the indexes in memory
            for m in sys.argv[2:]:
                try: measure(cfg, cl, qs, get, Api(m), m.split("/")[1])
                except (RuntimeError, SystemExit) as e: print(m, "STOPPED", e, flush=True)
    else:
        import random
        D = {p.stem: {r["q"]: r for r in rd(p)} for p in sorted(O.glob("*.jsonl")) if p.stem != "ledger"}; base = D.get("bge", {})
        for t, d in D.items():
            n = len(d); k = [q for q in d if q in base]; w = sum(d[q]["complete"] > base[q]["complete"] for q in k); l = sum(d[q]["complete"] < base[q]["complete"] for q in k)
            g = lambda f: "%d/%d" % (sum(r["complete"] for r in d.values() if f(r)), sum(1 for r in d.values() if f(r))); ms = sorted(r["ms"] or 0 for r in d.values())
            print("%-20s n=%d complete %.1f%% mean share %.3f | fa %s en %s | vs bge +%d -%d (n %d) | ms %s" % (t, n, 100*sum(r["complete"] for r in d.values())/n, sum(r["share"] for r in d.values())/n, g(lambda r: r["pool"].endswith("fa")), g(lambda r: r["pool"].endswith("en")), w, l, len(k), ms[n//2]))

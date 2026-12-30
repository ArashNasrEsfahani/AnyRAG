"""Can this PC's GPU do the frozen reranker step? Rescores OLD saved candidates (no new-test question, no API)."""
import glob, json, sys, time, types
from pathlib import Path
W = Path(__file__).resolve().parents[1]
import importlib.util as iu
sp = iu.spec_from_file_location("rerank", W.parent/"release/AnyRAG_clean/code/ragbench/retrieval/rerank.py"); R = iu.module_from_spec(sp); sp.loader.exec_module(R)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
import torch
rr = R.CrossEncoderReranker(model=str(W/"run_v3/reranker")).load()
print("torch", torch.__version__, "device", rr.device, "fp16", rr.fp16, "fallback", rr.fallback, "load ms", rr.load_ms, flush=True)
DIR = {"LAW-en":"LAW_en","LAW-fa":"LAW_fa","BOOK-en":"BOOK_en","BOOK-fa":"BOOK_fa","RPT-en":"D_en","RPT-fa":"A_fa"}
Q = {}
for f in glob.glob(str(W/"datasets_v2/questions/*_test.jsonl")):
    for l in open(f, encoding="utf-8"): x = json.loads(l); Q[x["id"]] = x["question"]
old, new, worst, same, n = [], [], 0, 0, 0
for p in sorted(DIR):
    ch = None
    for l in list(open(glob.glob(str(W/f"datasets_v2/test_run/runs/{p}/HR_6000/runs_*.jsonl"))[0], encoding="utf-8"))[:N]:
        r = json.loads(l); t = r["trace"]; top = t["top"]
        if ch is None:
            for d in glob.glob(str(W/f"indexes/_hybrid/*")):
                c = open(Path(d)/"chunks.jsonl", encoding="utf-8").readlines()
                if len(c) == t["chunks_total"]: ch = c; break
            if ch is None: print(p, "index with", t["chunks_total"], "chunks not found"); break
        s, info = rr.score(Q[r["question_id"]], [json.loads(ch[x[0]])["text"] for x in top])
        d = max(abs(a-x[4]) for a, x in zip(s, top)); worst = max(worst, d); n += 1
        o = sorted(range(len(s)), key=lambda i: -s[i]); same += o[:8] == list(range(8))
        old.append(t["rerank"]["ms"]/t["rerank"]["n"]); new.append(info["ms"]/len(s))
        print(p, "pairs", len(s), "ms", info["ms"], "max score diff %.3f" % d, "tokens", info["tokens_nonpad"], info["device"], flush=True)
m = sorted(new)[len(new)//2]; mo = sorted(old)[len(old)//2]
S = 324*3 + 324*3*2.27     # HR: 3 runs (same search, upper bound) + agent: 3 runs x 2.27 searches
print("median ms/pair here %.1f, old laptop %.1f; same top-8 order %d of %d; worst diff %.3f; peak MB %.0f" % (m, mo, same, n, worst, torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else 0))
print("all main runs: %.0f searches x 50 pairs = %.1f hours of reranking" % (S, S*50*m/3.6e6))

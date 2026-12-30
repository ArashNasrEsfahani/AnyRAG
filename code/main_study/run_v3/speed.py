"""Reranker settings on this GPU: time and score change against the present setting (old questions only)."""
import glob, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent; sys.path.insert(0, str(H/"code")); os.environ["HF_HUB_OFFLINE"] = "1"
from ragbench.retrieval import rerank as R
import torch
rr = R.CrossEncoderReranker(model=str(Path.home()/".anyrag_v3/reranker")).load(); assert rr.device == "cuda"
print("attention", rr._model.config._attn_implementation, "free MB", torch.cuda.mem_get_info()[0]>>20, flush=True)
J = []
for p in ("LAW-fa", "RPT-en"):
    r = json.loads(open(glob.glob(str(W/f"datasets_v2/test_run/runs/{p}/HR_6000/runs_*.jsonl"))[0], encoding="utf-8").readline()); t = r["trace"]
    for d in glob.glob(str(W/"indexes/_hybrid/*")):
        c = open(Path(d)/"chunks.jsonl", encoding="utf-8").readlines()
        if len(c) == t["chunks_total"]: break
    q = next(json.loads(l) for f in glob.glob(str(W/"datasets_v2/questions/*_test.jsonl")) for l in open(f, encoding="utf-8") if json.loads(l)["id"] == r["question_id"])["question"]
    J.append((q, [json.loads(c[x[0]])["text"] for x in t["top"]], [x[4] for x in t["top"]]))
def run(name):
    torch.cuda.reset_peak_memory_stats(); ms = []; d = 0
    for q, tx, old in J: s, i = rr.score(q, tx); ms.append(i["ms"]/len(tx)); d = max(d, max(abs(a-b) for a, b in zip(s, old)))
    print("%-14s ms/pair %s  max diff to old %.4f  peak MB %d %s" % (name, [round(m) for m in ms], d, torch.cuda.max_memory_allocated()>>20, rr.device), flush=True)
rr.score(J[0][0], J[0][1][:4])
for b in (16, 4): rr.batch_size = b; run("fp16 batch %d" % b)
rr._model.float(); torch.cuda.empty_cache()
for b in (16, 8, 4): rr.batch_size = b; run("fp32 batch %d" % b)

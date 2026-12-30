"""Candidate answer models on OLD test prompts. Prompts: saved HR 6,000 packs of the 90 answerable + 6 unanswerable old test questions.
bake_reader.py MODEL EFFORT"""
import json, os, sys, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
H = Path(__file__).resolve().parent; W = H.parent; os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), V3_STAGE="bakeoff"); sys.path[:0] = [str(H/"code"), str(H)]
from ragbench.contracts import answer_num_predict
from ragbench.config import load_config
from anyclient import Client
cfg = load_config(); m, eff = sys.argv[1:3]; tag = m.split("/")[-1]+"_"+eff; F = H/"bakeoff/reader"/(tag+".jsonl")
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []
qs = rd(W/"datasets_v2/test_freeze/questions/test_v2judge_all.jsonl"); done = {r["question_id"] for r in rd(F) if not r["error"]}; L = threading.Lock(); TL = threading.local()
def one(q):
    s = q["meta"]["setting"]; p = json.loads((W/"datasets_v2/test_run/packs/HYBRID_rerank-0c0612fe"/("%s__%s.json" % (q["id"], s))).read_text(encoding="utf-8")); err = None; r = None
    if not hasattr(TL, "c"): TL.c = Client(m, eff, extra=3000)
    try: r = TL.c.chat(p["messages"], num_predict=answer_num_predict(NS(answer_format=q["answer_format"]), cfg)); err = None if r.text.strip() else "empty (%s)" % r.done_reason
    except Exception as e: err = str(e)[:250]
    i = {"experiment_id": "bakeoff", "question_id": q["id"], "pool_id": q["pool_id"], "method": "HR", "options": {}, "reader": {"chat": m, "effort": eff}, "replicate": 0, "setting": s}; i["rid"] = hashlib.sha1(json.dumps(i, sort_keys=True).encode()).hexdigest()[:20]
    t = (r.text if r else "").strip(); x = {"question_id": q["id"], "approach": "HR", "setting": s, "answer_text": t, "abstained": t == cfg.evidence["abstain_token"], "error": err, "meta": {"identity": i, "answer_format": q["answer_format"]}, "in": r and r.prompt_tokens, "out": r and r.completion_tokens, "usd": r and r.cost_usd, "ms": r and r.ms}
    with L, open(F, "a", encoding="utf-8") as f: f.write(json.dumps(x, ensure_ascii=False)+"\n")
with ThreadPoolExecutor(6) as ex: list(ex.map(one, [q for q in qs if q["id"] not in done]))
R = [r for r in rd(F) if not r["error"]]; n = max(1, len(R)); print(tag, "ok", len(R), "errors", sum(bool(r["error"]) for r in rd(F)), "in %.0f out %.0f ms %d usd %.4f" % (sum(r["in"] for r in R)/n, sum(r["out"] for r in R)/n, sum(r["ms"] for r in R)/n, sum(r["usd"] or 0 for r in R)))

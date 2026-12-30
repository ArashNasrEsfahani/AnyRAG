"""Candidate judges on the 120 human-scored OLD answers (same rubric as the old test). bake_judge.py MODEL [effort]"""
import glob, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent; os.environ.setdefault("RAGBENCH_CONFIG", str(H/"config_v3.yaml")); os.environ.setdefault("V3_STAGE", "bakeoff")
sys.path[:0] = [str(H/"code"), str(H)]
from ragbench.tools import judge_multi as JM
from anyclient import Client
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
S = json.loads((W/"datasets_v2/test_run/test_results_human_sym.json").read_text(encoding="utf-8"))["per_question_glm_6000_sym"]
cells = {(a, q): (v[0], v[2]) for a, d in S.items() for q, v in d.items() if v[2].startswith("human_")}
qs = {q["id"]: q for q in rd(W/"datasets_v2/test_freeze/questions/test_v2judge_all.jsonl")}
recs = {}
for a in S:
    for f in glob.glob(str(W/"datasets_v2/test_run/runs/*"/a/"runs_*.jsonl")):
        for r in rd(f):
            if (a, r["question_id"]) in cells and not r.get("error"): recs[(a, r["question_id"])] = r
if __name__ == "__main__":
    m = sys.argv[1]; eff = sys.argv[2] if len(sys.argv) > 2 else "low"; tag = m.split("/")[-1]+"_"+eff; out = H/"bakeoff/judge"/tag; out.mkdir(parents=True, exist_ok=True)
    keys = sorted(recs); n = 6; cl = [Client(m, eff) for _ in range(n)]
    def w(i): return JM.judge_records({recs[k]["meta"]["identity"]["rid"]: recs[k] for k in keys[i::n]}, qs, cl[i], m, out/("s%d" % i), provider_pin=None, max_attempts=2, log=lambda *a: None)
    with ThreadPoolExecutor(n) as ex: R = list(ex.map(w, range(n)))
    L = [x for c in cl for x in c.log]
    print(tag, "cells", len(keys), "judged", sum(r["judged"] for r in R), "unparsed", sum(r["needs_adjudication"] for r in R), "failures", sum(r["failures"] for r in R), "in %.0f out %.0f tokens" % (sum(x[0] or 0 for x in L)/max(1, len(L)), sum(x[1] or 0 for x in L)/max(1, len(L))), "cost", round(sum(x[2] or 0 for x in L), 4), flush=True)

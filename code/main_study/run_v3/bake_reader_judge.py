import glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import bake_judge as B
from anyclient import Client
JM = B.JM; H = B.H
def load():
    D = {}
    for f in sorted((H/"bakeoff/reader").glob("*.jsonl")): D[f.stem] = {r["question_id"]: r for r in B.rd(f) if not r["error"]}
    D["glm-5.3-flash_old"] = {r["question_id"]: r for f in glob.glob(str(B.W/"datasets_v2/test_run/runs/*/HR_6000/runs_*.jsonl")) for r in B.rd(f) if not r.get("error")}
    return D
if __name__ == "__main__":
    D = load(); m = sys.argv[1]
    if m != "report":
        R = [r for d in D.values() for r in d.values()]; n = 8; o = H/"bakeoff/reader_judge"/m.split("/")[-1]; cl = [Client(m, "low") for _ in range(n)]
        def w(i): return JM.judge_records({r["meta"]["identity"]["rid"]: r for r in R if int(r["meta"]["identity"]["rid"][:6], 16) % n == i}, B.qs, cl[i], m, o/("s%d" % i), max_attempts=2, log=lambda *a: None)
        with ThreadPoolExecutor(n) as ex: S = list(ex.map(w, range(n)))
        print(m, {k: sum(s[k] for s in S) for k in ("judged", "rule", "failures", "needs_adjudication")})
    else:
        for j in sorted((H/"bakeoff/reader_judge").iterdir()):
            if not j.is_dir(): continue
            V = {x["rid"]: x["strict"] for f in j.glob("s*/verdicts_*.jsonl") for x in B.rd(f)}; print("judge", j.name)
            for t, d in D.items():
                g = lambda c: "%d/%d" % (sum(V[r["meta"]["identity"]["rid"]] for q, r in d.items() if c(q) and r["meta"]["identity"]["rid"] in V), sum(1 for q, r in d.items() if c(q) and r["meta"]["identity"]["rid"] in V)); ab = lambda q: "-AB-" in q
                print("  %-32s answerable %s  fa %s en %s  refuses correctly %s  abstains wrongly %d  mean chars %d" % (t, g(lambda q: not ab(q)), g(lambda q: not ab(q) and "-fa-" in q), g(lambda q: not ab(q) and "-en-" in q), g(ab), sum(bool(r.get("abstained")) for q, r in d.items() if not ab(q)), sum(len(r["answer_text"]) for r in d.values())/max(1, len(d))))

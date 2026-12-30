"""Scoring team: two cheap judges read every answer, a third settles disagreements (same result as a majority of three).
judge_team.py --stage judges --questions F --runs FILE [FILE...] --out DIR
GLM's answers:    DeepSeek V4.1 Flash + Claude Haiku 5.5, Claude Opus 5.6 settles.
Claude's answers: DeepSeek V4.1 Flash + GPT-6 Luna, Gemini 3.7 Flash settles (no Claude model scores Claude).
Identical answers to one question are scored once. Resumable. A verdict missing after 3 attempts stays missing and is reported."""
import argparse, collections, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True); ap.add_argument("--questions", required=True); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
H = Path(__file__).resolve().parent; os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), V3_STAGE=a.stage); sys.path[:0] = [str(H/"code"), str(H)]
from ragbench.tools import judge_multi as JM
from anyclient import Client
DS, HA, OP, LU, GE = "deepseek/deepseek-v4.1-flash-1214", "claude-haiku-5-5", "claude-opus-5-6", "openai/gpt-6-luna", "google/gemini-3.7-flash"
TEAM = {"glm": (DS, HA, OP), "claude": (DS, LU, GE)}
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
out = Path(a.out); qs = {q["id"]: q for q in rd(a.questions)}; R = {}; BAD = {}
for f in a.runs:
    for r in rd(f):
        if r["question_id"] in qs and r["error"]: BAD[r["meta"]["identity"]["rid"]] = r
        if r["question_id"] in qs and not r["error"]: R[r["meta"]["identity"]["rid"]] = r
fam = lambda r: "claude" if "claude" in r["meta"]["identity"]["reader"]["chat"] else "glm"
uk = lambda r: hashlib.sha1((fam(r)+"\0"+r["question_id"]+"\0"+r["answer_text"].strip()).encode()).hexdigest()[:20]
U = {}                                             # one record per different answer; its id depends only on the text, so reruns find it
for i in sorted(R):
    r = R[i]; k = uk(r)
    if k not in U: c = json.loads(json.dumps(r)); c["meta"]["identity"]["rid"] = k; c["meta"]["identity"]["replicate"] = 0; U[k] = c
def run(m, keys):
    keys = sorted(keys); n = 12; d = out/m.split("/")[-1]                # folders do not depend on --workers
    have = lambda: {x["rid"]: x for f in sorted(d.glob("s*/verdicts_*.jsonl")) for x in rd(f)}
    V = have(); ask = [k for k in keys if k not in V]; print(m, "asked", len(ask), "of", len(keys), flush=True)
    def w(i):
        S = {k: U[k] for k in ask if int(k[:6], 16) % n == i}
        return JM.judge_records(S, qs, Client(m, "low"), m, d/("s%d" % i), max_attempts=3, retry_failures=True, log=lambda *x: None) if S else {}
    if ask:
        with ThreadPoolExecutor(a.workers) as ex: list(ex.map(w, range(n)))
        V = have()
    return {k: V[k] for k in keys if k in V}
F = []; st = collections.Counter()
for t, (m1, m2, m3) in TEAM.items():
    K = [k for k in U if fam(U[k]) == t]
    if not K: continue
    with ThreadPoolExecutor(2) as ex: v1, v2 = ex.map(lambda m: run(m, K), (m1, m2))
    D = [k for k in K if k not in v1 or k not in v2 or v1[k]["strict"] != v2[k]["strict"]]; v3 = run(m3, D); st[t+" settled"] = len(D)
    for k in K:
        v = [x[k]["strict"] for x in (v1, v2, v3) if k in x]; s = 1 if v.count(1) >= 2 else 0 if v.count(0) >= 2 else None
        F.append({"key": k, "strict": s, "votes": {m: x[k]["strict"] for m, x in ((m1, v1), (m2, v2), (m3, v3)) if k in x}}); st[t+" different answers"] += 1; st["no majority"] += s is None
B = {x["key"]: x for x in F}
with open(out/"final.jsonl", "w", encoding="utf-8") as f:
    for i, r in sorted(R.items()):
        x = B[uk(r)]; f.write(json.dumps({"rid": i, "question_id": r["question_id"], "approach": r["approach"], "replicate": r["replicate"], "reader": r["meta"]["identity"]["reader"]["chat"], "strict": x["strict"], "votes": x["votes"], "key": x["key"]})+"\n")
    for i, r in sorted(BAD.items()):
        if i not in R: st["system errors counted as wrong"] += 1; f.write(json.dumps({"rid": i, "question_id": r["question_id"], "approach": r["approach"], "replicate": r["replicate"], "reader": r["meta"]["identity"]["reader"]["chat"], "strict": 0, "votes": {}, "error": r["error"]})+"\n")
print("answers", len(R), dict(st))

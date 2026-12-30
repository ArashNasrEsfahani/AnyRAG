"""Blind scoring page, final version. Three samples, never named on the page: random (12 answers of every system, half Persian; as planned);
pairs (ADDED 2026-12-26: 20 questions each for HR/HYBRID and AGENT/HR whose first runs got different verdicts, both answers); open (answers without a verdict)."""
import collections, hashlib, json, random, glob
from pathlib import Path
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
q = {x["id"]: x for x in rd("questions/v3_all.jsonl")}; fin = {x["rid"]: x for x in rd("final/judge/final.jsonl")}; S = collections.defaultdict(dict); no = []
SYS = {("glm", x) for x in ("HYBRID", "HR", "AGENT", "HR15500", "LEX5B", "SETR")} | {("claude", x) for x in ("HYBRID", "HR", "AGENT")}
for f in glob.glob("final/glm/*.jsonl")+glob.glob("final/sonnet/*.jsonl")+glob.glob("final/replay/**/*.jsonl", recursive=True):
    if "ledger" in f: continue
    for r in rd(f):
        if "meta" not in r or r.get("error"): continue
        i = r["meta"]["identity"]; s = ("claude" if "claude" in i["reader"]["chat"] else "glm", r["approach"]); v = fin.get(i["rid"])
        if s not in SYS or v is None or not q[r["question_id"]]["meta"]["v2"]["answerable"]: continue
        x = (r["question_id"], r["answer_text"].strip(), i["rid"])
        if v["strict"] is None: no.append((s, x))
        elif r["replicate"] == 0: S[s][x[0]] = (x, v["strict"])
assert set(S) == SYS, set(S) ^ SYS
R = random.Random(20261226); L = lambda i: q[i]["meta"]["v2"]["language"]; pick = []
for s in sorted(S):
    for l in ("en", "fa"): pick += [("random", s, S[s][i][0]) for i in R.sample(sorted(i for i in S[s] if L(i) == l), 6)]
for a, b in ((("glm", "HR"), ("glm", "HYBRID")), (("glm", "AGENT"), ("glm", "HR"))):
    for l in ("en", "fa"):
        d = sorted(i for i in set(S[a]) & set(S[b]) if L(i) == l and S[a][i][1] != S[b][i][1]); print("different verdicts", a[1], b[1], l, len(d))
        for i in R.sample(d, 10): pick += [("pair %s-%s" % (a[1], b[1]), a, S[a][i][0]), ("pair %s-%s" % (a[1], b[1]), b, S[b][i][0])]
pick += [("open", s, x) for s, x in sorted(no)]
g = collections.defaultdict(list)
for n, s, (i, a, rid) in pick: g[i, a].append([n, *s, rid])
by = collections.defaultdict(list)
for i, a in g: by[i].append(a)
ids = sorted(by); R.shuffle(ids); items = []; key = {}
for i in ids:
    A = sorted(by[i]); R.shuffle(A); v = q[i]["meta"]["v2"]
    for a in A:
        h = hashlib.sha1((i+a).encode()).hexdigest()[:10]; key[h] = g[i, a]
        items.append({"id": h, "l": v["language"], "q": v["question"], "g": v["expected_answer"], "r": [x["proposition"] for x in v["requirements"] if x.get("required", True)], "e": [(e.get("doc_title") or "", e["quote"]) for e in v["evidence"]], "a": a})
out = Path("human"); out.mkdir(exist_ok=True); (out/"key.json").write_text(json.dumps(key, indent=0), encoding="utf-8")
T = Path("build_rescore.py").read_text(encoding="utf-8"); T = T[T.index("T='''")+5:]; T = T[:T.index("'''")]
for a, b in (("Rescore old answers", "Score answers"), ("anyrag_rescore_v1", "anyrag_final_v2"), ("rescore_results.json", "answer_scores.json")): assert a in T; T = T.replace(a, b)
h = T.replace("__D__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")); (out/"score_answers.html").write_text(h, encoding="utf-8")
print(collections.Counter(p[0] for p in pick), "answers", len(pick), "on page", len(items), "questions", len(ids), collections.Counter(x["l"] for x in items)); print("system names on page:", [w for w in ("HYBRID", "HR15500", "SETR", "LEX5B", "glm-5", "sonnet") if w in T])

"""Blind scoring page for the new answers. The same number from every system, drawn at random; the system is never shown.
build_human.py QUESTIONS OUT_DIR PER_SYSTEM FINAL.jsonl RUNFILE...   The two annotators save one file."""
import collections, glob, hashlib, json, random, sys
from pathlib import Path
Q, out, n, fin, *runs = sys.argv[1:]; n = int(n); out = Path(out); out.mkdir(parents=True, exist_ok=True); rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
q = {x["id"]: x for x in rd(Q)}; have = {x["rid"] for x in rd(fin) if x["strict"] is not None and not x.get("error")}; S = collections.defaultdict(list)
for f in runs:
    for r in rd(f):
        i = r["meta"]["identity"]
        if r["error"] or i["rid"] not in have or r["replicate"] != 0 or q[r["question_id"]]["answer_type"] == "unanswerable": continue
        S["claude" if "claude" in i["reader"]["chat"] else "glm", r["approach"]].append((r["question_id"], r["answer_text"].strip(), i["rid"]))
R = random.Random(20261225); pick = []
for s in sorted(S):                                      # half Persian, half English in every system
    L = sorted(set(S[s])); d = collections.defaultdict(list)
    for x in L: d[q[x[0]]["meta"]["v2"]["language"]].append(x)
    for l, m in zip(sorted(d), (n-n//2, n//2)): pick += [(s, x) for x in R.sample(d[l], min(m, len(d[l])))]
g = collections.defaultdict(list)
for s, (i, a, rid) in pick: g[i, a].append([*s, rid])
by = collections.defaultdict(list)
for i, a in g: by[i].append(a)
ids = sorted(by); R.shuffle(ids); items = []; key = {}
for i in ids:
    A = sorted(by[i]); R.shuffle(A); v = q[i]["meta"]["v2"]
    for a in A:
        h = hashlib.sha1((i+a).encode()).hexdigest()[:10]; key[h] = g[i, a]
        items.append({"id": h, "l": v["language"], "q": v["question"], "g": v["expected_answer"], "r": [x["proposition"] for x in v["requirements"] if x.get("required", True)], "e": [(e.get("doc_title") or "", e["quote"]) for e in v["evidence"]], "a": a})
(out/"key.json").write_text(json.dumps(key, indent=0), encoding="utf-8")
T = Path(__file__).with_name("build_rescore.py").read_text(encoding="utf-8"); T = T[T.index("T='''")+5:]; T = T[:T.index("'''")]
for a, b in (("Rescore old answers", "Score answers"), ("anyrag_rescore_v1", "anyrag_final_v1"), ("rescore_results.json", "answer_scores.json")): assert a in T; T = T.replace(a, b)
(out/"score_answers.html").write_text(T.replace("__D__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
print("systems", {"/".join(s): sum(p[0] == s for p in pick) for s in sorted(S)}, "answers", len(pick), "on page", len(items), "questions", len(ids))

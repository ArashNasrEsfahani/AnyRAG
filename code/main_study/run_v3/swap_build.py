"""Builds the swap packs from HR run files. No model call.  swap_build.py QUESTIONS RUNDIR OUT"""
import json, sys
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; WORK = H.parent; sys.path.insert(0, str(WORK/"swap_v3"))
import swap as W
from locate import locate
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
qs = {q["id"]: q for q in rd(sys.argv[1])}; DOCS = {}
def doc(i):
    if i not in DOCS:
        j = json.loads((WORK/"corpus/docs"/(i.replace("/", "_")+".json")).read_text(encoding="utf-8")); DOCS[i] = (j["text"], sorted(tuple(u["span"]) for u in j["units"]), j["title"])
    return DOCS[i]
def ev(e):
    t, u, title = doc(e["doc_id"]); z = locate(e["quote"], t, e.get("start"))
    if not z: raise W.Unfair("evidence not found in the document text")
    return {"id": e["id"], "title": e.get("doc_title") or title, "quote": t[z[0]:z[1]], "passage": W.widen(t, u, *z)}
n, why, out, seen = Counter(), Counter(), [], set()
for f in sorted(Path(sys.argv[2]).glob("HR_*.jsonl")):
    for r in rd(f):
        q = qs.get(r["question_id"]); v = q and q["meta"]["v2"]
        if not v or not v["answerable"] or r["error"] or r["question_id"] in seen: continue
        seen.add(r["question_id"]); user = r["answer_messages"][1]["content"]; b, tail = W.split_user(user); items = W.parse(b); assert W.join_user(items, tail) == user
        wide = W.parse(r["trace"]["wide"]); assert [h for h, _ in wide[:len(items)]] == [h for h, _ in items]
        try: E = [ev(e) for e in v["evidence"]]
        except W.Unfair as x: why["both: "+str(x)] += 1; continue
        kind, p, y = W.build(items, E, v["evidence_bundles"], wide[len(items):], v["question"], v["expected_answer"]); n[kind] += 1
        if not p: why[kind+": "+y] += 1; continue
        n[kind+"_built"] += 1
        for k in ((kind, kind+"_SHAM")): out.append({"question_id": q["id"], "approach": k, "pool_id": r["pool_id"], "setting": r["setting"], "answer_format": r["meta"]["answer_format"], "source_group": q.get("source_block"), "messages": [r["answer_messages"][0], {"role": "user", "content": W.join_user(p[k], tail)}], "info": p["info"]})
Path(sys.argv[3]).write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in out), encoding="utf-8", newline="\n")
print(dict(n), "excluded", dict(why), "prompts", len(out))

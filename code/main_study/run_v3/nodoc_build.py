"""Prompts for the no-documents run: the Hybrid prompt's own rules without evidence. nodoc_build.py RUNDIR OUT"""
import json, sys
from pathlib import Path
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
A = ("Use only the numbered evidence passages in the user message.", "No documents are given. Answer from what you know.")
B = ("If the answer is not there, reply", "If you do not know the answer, reply")
out = []; seen = set()
for f in sorted(Path(sys.argv[1]).glob("HYBRID_*.jsonl")):
    for r in rd(f):
        if r["error"] or r["question_id"] in seen: continue
        seen.add(r["question_id"]); s, u = (m["content"] for m in r["answer_messages"])
        for a, b in (A, B): assert s.count(a) == 1, a; s = s.replace(a, b)
        i = u.rindex("\nQuestion: "); out.append({"question_id": r["question_id"], "approach": "NODOC", "pool_id": r["pool_id"], "setting": r["setting"], "answer_format": r["meta"]["answer_format"], "source_group": None, "messages": [{"role": "system", "content": s}, {"role": "user", "content": u[i+1:]}]})
Path(sys.argv[2]).write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in out), encoding="utf-8", newline="\n"); print("prompts", len(out))

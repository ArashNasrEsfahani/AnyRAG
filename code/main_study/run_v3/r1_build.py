"""R1: the saved Hybrid and HR prompts for the second answer model. r1_build.py RUNDIR OUT"""
import json, sys
from pathlib import Path
out = []; seen = {}
for x in ("HYBRID", "HR"):
    for f in sorted(Path(sys.argv[1]).glob(x+"_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r["error"]: continue
            k = (x, r["question_id"]); m = json.dumps(r["answer_messages"], ensure_ascii=False)
            if k in seen: assert seen[k] == m, k; continue
            seen[k] = m; out.append({"question_id": r["question_id"], "approach": x, "pool_id": r["pool_id"], "setting": r["setting"], "answer_format": r["meta"]["answer_format"], "source_group": None, "messages": r["answer_messages"]})
Path(sys.argv[2]).write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in out), encoding="utf-8", newline="\n"); print("prompts", len(out))

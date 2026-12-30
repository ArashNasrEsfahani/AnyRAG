"""Every planned answer exists or failed twice."""
import json, sys, collections
from pathlib import Path
from offline import counts
H = Path(__file__).resolve().parent; rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []
ids = collections.defaultdict(list)
for q in rd(H/"questions/v3_all.jsonl"): ids[q["pool_id"]].append(q["id"])
bad = 0; n = 0; err = 0
for d, arms in (("glm", {"HYBRID": 2, "HR": 2, "AGENT": 2, "HR15500": 1, "SETR": 1, "LEX5B": 1}), ("sonnet", {"AGENT": 1})):
    for x, reps in arms.items():
        for p, I in ids.items():
            st = collections.defaultdict(list)
            for r in rd(H/"final"/d/("%s_%s.jsonl" % (x, p))): st[r["question_id"], r["replicate"]].append(r["error"])
            m = 0
            for i in I:
                for k in range(reps):
                    v = st.get((i, k), []); n += 1
                    if not all(v): continue
                    if sum(map(counts, v)) >= 2: err += 1
                    else: m += 1
            if m: print("missing", d, x, p, m)
            bad += m
print("planned", n, "missing", bad, "failed twice", err); sys.exit(bool(bad))

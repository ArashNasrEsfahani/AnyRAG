"""Accuracy by completeness of the pack in the new test (descriptive, added 2026-12-26). Uses extra_v3's own matcher."""
import sys, json, collections, statistics as st
from pathlib import Path
sys.argv = ["x", "questions/v3_all.jsonl", "final", "final/judge/final.jsonl", "none"]
s = Path("extra_v3.py").read_text(encoding="utf-8"); s = s[:s.index("\nout = {")].replace("Path(__file__)", "Path('extra_v3.py')")
exec(s)
fin_ = {(r["question_id"], r["approach"], "claude" if "claude" in r["reader"] else "glm", r["replicate"]): r["strict"] for r in rd("final/judge/final.jsonl")}
known = {r["question_id"] for r in rd("final/judge/final.jsonl") if r["approach"] == "NODOC" and r["strict"] and Q[r["question_id"]]["answerable"]}
out = {}
for k, d in C.items():
    a = k.replace(" Claude", ""); side = "claude" if "Claude" in k else "glm"; T = collections.Counter()
    for (q, n), ok in d.items():
        v = fin_.get((q, a, side, n))
        for z in ("all", Q[q]["tier"], Q[q]["language"], "known" if q in known else "unknown"): T[z, ok, v] += 1
    out[k] = {z: {"complete": [T[z, True, 1], sum(T[z, True, x] for x in (0, 1, None))], "incomplete": [T[z, False, 1], sum(T[z, False, x] for x in (0, 1, None))]} for z in ("all", "T1", "T2", "T3", "fa", "en", "unknown")}
    wrong = T["all", True, 0]+T["all", False, 0]; print(k, {z: ("%d/%d" % tuple(x["complete"]), "%d/%d" % tuple(x["incomplete"])) for z, x in out[k].items()}, "wrong with incomplete %.0f%%" % (100*T["all", False, 0]/wrong))
Path("final/reach.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print({k: (round(st.median(v)), round(st.mean(v))) for k, v in chars.items()}, "known", len(known))

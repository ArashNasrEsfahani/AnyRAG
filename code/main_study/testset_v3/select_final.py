"""Build final/questions.jsonl from the reviewed files. Drops rest on overlap, clarity and correctness only
(reviewer reports, 2026-12-24); no system was run on any question. Prints ids and counts, never question text."""
import json, collections, pathlib, sys, hashlib
H = pathlib.Path(__file__).parent; ROOT = H.parent.parent
NEED = {"T1": 8, "T2": 21, "T3": 21, "AB": 4}
DROP = {
 "LAW-en": "T1-007 T1-009 T2-001 T2-012 T2-018 T3-013 AB-004",
 "BOOK-en": "T1-005 T1-007 T1-008 T1-009 T2-008 T2-009 AB-004",
 "RPT-en": "T1-003 T1-004 T1-007 T1-009 T2-003 T2-012 T2-015 T2-019 T2-004 T2-008 T3-006 T3-008 T3-016 AB-003",
 "LAW-fa": "T1-004 T2-015 T2-021 T2-024 T1-007 T2-006 T1-001 T1-002 T3-021 T2-013 T2-001 T2-019 T3-004 AB-004",
 "RPT-fa": "T1-004 T1-007 T1-008 T3-009 AB-001",
 "BOOK-fa": "T1-003 T1-006 T2-005 T2-006 T2-008 T2-009 T2-010 T2-018 T2-019 T2-020 T2-022 T2-023 T2-003 T2-004 T2-021 T2-024",
}
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []
texts, out, bad = {}, [], []
for cell, d in DROP.items():
    rows = load(H/f"review/{cell}.reviewed.jsonl") + load(H/f"review/{cell}.extra.reviewed.jsonl")
    if not rows: print(cell, "NOT REVIEWED YET"); bad.append(cell); continue
    drop = {f"V3-{cell}-{x}" for x in d.split()}; ids = {r["id"] for r in rows}
    if drop - ids: bad.append(cell); print(cell, "unknown drop ids", sorted(drop - ids))
    keep = [r for r in rows if r["id"] not in drop]
    n = collections.Counter(r["tier"] for r in keep); ok = dict(n) == NEED
    if not ok: bad.append(cell)
    for r in keep:
        ev = {e["id"]: e for e in r["evidence"]}; req = {q["id"] for q in r["requirements"]}
        for e in r["evidence"]:
            t = texts.setdefault(e["doc"], (ROOT/"corpus/extracted"/e["doc"]/"document.md").read_text(encoding="utf-8"))
            if e["quote"] not in t: bad.append(r["id"]); print("quote not found", r["id"], e["id"])
        for b in r["bundles"]:
            docs = {ev[x]["doc"] for x in b}; got = {s for x in b for s in ev[x]["supports"]}
            if not req <= got or (r["tier"] == "T3") != (len(docs) > 1): bad.append(r["id"]); print("bundle problem", r["id"])
        if r["tier"] != "AB" and not r["bundles"] or r["tier"] == "AB" and r["evidence"]: bad.append(r["id"]); print("evidence problem", r["id"])
        if r["pool_id"] != cell: bad.append(r["id"]); print("pool problem", r["id"])
    print(cell, dict(sorted(n.items())), "OK" if ok else "COUNT MISMATCH", "| docs", len({e["doc"] for r in keep for e in r["evidence"]}))
    out += keep
if len({r["id"] for r in out}) != len(out): bad.append("dup ids"); print("duplicate ids")
print("total", len(out), "answerable", sum(r["tier"] != "AB" for r in out))
print("traps", dict(collections.Counter(t for r in out for t in r["traps"]).most_common()))
print("formats", dict(collections.Counter(r["answer_format"] for r in out)))
if bad: sys.exit("not written; open: " + ", ".join(sorted(set(bad))))
(H/"final").mkdir(exist_ok=True); f = H/"final/questions.jsonl"
if f.exists(): sys.exit("final/questions.jsonl exists; not overwritten")
f.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in out), encoding="utf-8", newline="\n")
print("written", hashlib.sha256(f.read_bytes()).hexdigest())

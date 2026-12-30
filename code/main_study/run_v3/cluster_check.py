"""ADDED AFTER THE PLAN (2026-12-26, after the results were seen, on a referee's advice): the planned comparisons with questions grouped by document.
first = the document of the first evidence passage; linked = all questions connected through any shared evidence document."""
import json, sys
from collections import Counter
from pathlib import Path
sys.argv = ["x", "questions/v3_all.jsonl", "none", "final/judge/final.jsonl"]
src = Path("analyze_v3.py").read_text(encoding="utf-8"); exec(src[:src.index("\nout = {")].replace("Path(__file__)", "Path('analyze_v3.py')"))
def docs(o, s):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("doc", "doc_id", "document") and isinstance(v, str): s.append(v)
            else: docs(v, s)
    elif isinstance(o, list):
        for v in o: docs(v, s)
    return s
D = {i: docs(V[i]["evidence"], []) or docs(Q[i], []) for i in Q if V[i]["answerable"]}; assert all(D.values())
par = {}
def root(x):
    par.setdefault(x, x)
    while par[x] != x: x = par[x]
    return x
for v in D.values():
    for d in v[1:]: par[root(d)] = root(v[0])
G = {"first": lambda i: D[i][0], "linked": lambda i: root(D[i][0])}; res = {}
P = {**M, "HR15500-HR": (g("HR15500"), g("HR")), "AGENT-HR15500": (g("AGENT"), g("HR15500")), "LEX5B-HR": (g("LEX5B"), g("HR")), "SETR-HR": (g("SETR"), g("HR")), "R1 HR-HYBRID Claude": (c("HR"), c("HYBRID")), "R2 AGENT-HR Claude": (c("AGENT"), c("HR")), "R3 ADD-control Claude": (c("ADD"), c("ADD_SHAM")), "R3 control-REMOVE Claude": (c("REMOVE_SHAM"), c("REMOVE"))}
for n, f in G.items():
    k = Counter(f(i) for i in D); print("==", n, "groups", len(k), "largest", max(k.values()))
    group = f; res[n] = {}
    for name, (a, b) in P.items():
        w = worst(T, a, b); res[n][name] = w; print("%-26s" % name, " | ".join("%+.1f [%.1f, %.1f] p=%.4f groups=%d" % (w[s]["effect_pp"], *w[s]["ci_pp"], w[s]["p"], w[s]["clusters"]) for s in ("lo", "hi")))
Path("final/cluster_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

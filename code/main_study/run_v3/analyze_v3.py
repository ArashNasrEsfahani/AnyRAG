"""The planned analysis, nothing else. analyze_v3.py QUESTIONS OUT.json FINAL.jsonl [FINAL.jsonl ...]
Score of a question = mean over its runs. An answer without a verdict is counted as wrong and as right (lo, hi); a main test passes only if it passes in both."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent/"swap_v3"))
from swap import effect
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
Q = {q["id"]: q for q in rd(sys.argv[1])}; V = {i: q["meta"]["v2"] for i, q in Q.items()}
def group(i):
    g = Q[i].get("source_block")
    if not g: sys.exit("no source group for "+i)
    return g
R = [r for f in sys.argv[3:] for r in rd(f)]; GLM = "glm"; CL = "claude"
def table(judge=None):
    T = defaultdict(lambda: defaultdict(list))
    for r in R:
        s = r["strict"] if judge is None else r["votes"].get(judge)
        T[r["approach"], CL if "claude" in r["reader"] else GLM][r["question_id"]].append(s)
    return T
def score(T, k, fill): return {i: sum(fill if s is None else s for s in v)/len(v) for i, v in T[k].items()} if k in T else {}
def rows(T, a, b, fill=0, keep=lambda i: True):
    x, y = score(T, a, fill), score(T, b, fill); return [(i, group(i), x[i], y[i]) for i in sorted(set(x) & set(y)) if V[i]["answerable"] and keep(i)]
def worst(T, a, b, keep=lambda i: True):
    """missing verdicts against the difference, then for it"""
    lo = [(p[0], p[1], p[2], q[3]) for p, q in zip(rows(T, a, b, 0, keep), rows(T, a, b, 1, keep))]; hi = [(p[0], p[1], q[2], p[3]) for p, q in zip(rows(T, a, b, 0, keep), rows(T, a, b, 1, keep))]
    return {"lo": effect(lo), "hi": effect(hi)} if lo else None
def holm(P):
    o = sorted(P, key=P.get); out = {}; m = 0
    for j, k in enumerate(o): m = max(m, min(1, (len(o)-j)*P[k])); out[k] = m
    return out
def label_perm(T, a, b, n=10000):
    """difference of the effect between Persian and English; language labels permuted over source groups"""
    d = defaultdict(list); L = {}
    for i, g, x, y in rows(T, a, b): d[g].append(x-y); L.setdefault(g, V[i]["language"])
    G = sorted(d); lab = [L[g] for g in G]
    def f(l):
        s = {"fa": [0, 0], "en": [0, 0]}
        for g, z in zip(G, l): s[z][0] += sum(d[g]); s[z][1] += len(d[g])
        return 100*(s["fa"][0]/s["fa"][1]-s["en"][0]/s["en"][1]) if s["fa"][1] and s["en"][1] else 0
    o = f(lab); r = random.Random(0); e = 0
    for _ in range(n): z = lab[:]; r.shuffle(z); e += abs(f(z)) >= abs(o)-1e-9
    return {"fa_minus_en_pp": o, "p": (e+1)/(n+1)}
T = table(); g = lambda x: (x, GLM); c = lambda x: (x, CL)
M = {"A HR-HYBRID": (g("HR"), g("HYBRID")), "B AGENT-HR": (g("AGENT"), g("HR")), "C1 ADD-control": (g("ADD"), g("ADD_SHAM")), "C2 control-REMOVE": (g("REMOVE_SHAM"), g("REMOVE"))}
out = {"main": {k: worst(T, *v) for k, v in M.items()}}
for side in ("lo", "hi"):
    for fam in (("A HR-HYBRID", "B AGENT-HR"), ("C1 ADD-control", "C2 control-REMOVE")):
        P = {k: out["main"][k][side]["p"] for k in fam if out["main"][k]}
        for k, p in holm(P).items(): out["main"][k][side]["p_holm"] = p
for k, v in out["main"].items():
    if v: v["passes"] = all(v[s]["p_holm"] < .05 and v[s]["effect_pp"] > 0 for s in ("lo", "hi"))
S = {"HR15500-HR": (g("HR15500"), g("HR")), "AGENT-HR15500": (g("AGENT"), g("HR15500")), "LEX5B-HR": (g("LEX5B"), g("HR")), "SETR-HR": (g("SETR"), g("HR")), "R1 HR-HYBRID Claude": (c("HR"), c("HYBRID")), "R2 AGENT-HR Claude": (c("AGENT"), c("HR")), "R3 ADD-control Claude": (c("ADD"), c("ADD_SHAM")), "R3 control-REMOVE Claude": (c("REMOVE_SHAM"), c("REMOVE")), "AGENT Claude-GLM": (c("AGENT"), g("AGENT"))}
eff = lambda t, a, b, keep=lambda i: True: (lambda r: effect(r) if len(r) > 1 else None)(rows(t, a, b, 0, keep))
out["secondary"] = {k: eff(T, *v) for k, v in S.items()}
J = sorted({j for r in R for j in r["votes"]}); out["per_judge"] = {j: {k: eff(table(j), *v) for k, v in M.items()} for j in J if sum(j in r["votes"] for r in R) > .9*sum("glm" in r["reader"] for r in R)}
lp = {k: label_perm(T, *M[k]) for k in ("A HR-HYBRID", "B AGENT-HR") if out["main"][k]}; h = holm({k: x["p"] for k, x in lp.items()}); out["language_difference"] = {k: dict(x, p_holm=h[k]) for k, x in lp.items()}
out["by_language"] = {l: {k: eff(T, *v, lambda i: V[i]["language"] == l) for k, v in M.items()} for l in ("fa", "en")}
out["by_tier"] = {t: {k: eff(T, *v, lambda i: V[i]["tier"] == t) for k, v in M.items()} for t in sorted({v["tier"] for v in V.values() if v["answerable"]})}
known = {i for i, s in score(T, g("NODOC"), 0).items() if s > 0}; out["swap_without_known"] = {k: eff(T, *M[k], lambda i: i not in known) for k in ("C1 ADD-control", "C2 control-REMOVE")}; out["known_without_documents"] = len([i for i in known if V[i]["answerable"]])
acc = {}
for k in sorted(T):
    s = score(T, k, 0); A = [i for i in s if V[i]["answerable"]]; U = [i for i in s if not V[i]["answerable"]]
    acc[" ".join(k)] = {"n": len(A), "acc": round(100*sum(s[i] for i in A)/max(1, len(A)), 1), **{l: round(100*sum(s[i] for i in A if V[i]["language"] == l)/max(1, sum(V[i]["language"] == l for i in A)), 1) for l in ("fa", "en")}, "refusals": "%g/%d" % (sum(s[i] for i in U), len(U)), "no_verdict": sum(x is None for v in T[k].values() for x in v)}
out["accuracy"] = acc; Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
F = lambda e: "none" if not e else "%+.1f pp [%.1f, %.1f] p=%.3f n=%d groups=%d" % (e["effect_pp"], *e["ci_pp"], e["p"], e["n"], e["clusters"])
for k, v in acc.items(): print("%-22s" % k, v)
for k, v in out["main"].items():
    if v: print(k, F(v["lo"]), "| hi", F(v["hi"]), "holm %.3f" % v["lo"]["p_holm"], "PASS" if v["passes"] else "no")
for k, v in out["secondary"].items(): print("  ", k, F(v))
print("language", out["language_difference"]); print("known without documents", out["known_without_documents"])

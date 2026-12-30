"""Power check for the plan, from the OLD test's saved verdicts only (no API). py -3 power.py -> power.json
Per-question differences of the old test are resampled to 300 questions; the assumed effect is set by shrinking them."""
import glob, json
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[1]; PH = W / "posthoc_2026-11"
rng = np.random.default_rng(0)
jl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
Q = [q["id"] for q in jl(W/"datasets_v2/test_freeze/questions/test_v2judge_all.jsonl") if q["meta"]["v2"]["answerable"]]
cells = {(c["arm"], c["q"]): c for c in json.loads((PH/"S7_analysis/reach.json").read_text(encoding="utf-8"))["per_cell"]}

def reps(arm):
    """question -> run scores: saved run + the two later repeats; unresolved verdicts are left out"""
    out = {q: [cells[(arm, q)]["lo"]] if cells[(arm, q)]["lo"] == cells[(arm, q)]["hi"] else [] for q in Q}
    for f in glob.glob(str(PH/"S2b_variance/exp1_reader"/arm/"judge/verdicts_*.jsonl")):
        for v in jl(f):
            if v["question_id"] in out: out[v["question_id"]].append(v["strict"])
    return out
hy, hr = reps("HYBRID_6000"), reps("HR_6000")
ag = {}
for f in glob.glob(str(PH/"S9_gpu/judge/HYBRID_AGENT/**/verdicts_*.jsonl"), recursive=True):
    for v in jl(f):
        if v["question_id"] in hy: ag.setdefault(v["question_id"], []).append(v["strict"])
print("runs per question", np.mean([len(v) for v in hy.values()]), np.mean([len(v) for v in hr.values()]), "agent q", len(ag))
dif = lambda a, b: np.array([np.mean(a[q]) - np.mean(b[q]) for q in Q if a.get(q) and b.get(q)])
Z = {"0.05": 1.95996, "0.025": 2.24140}

def power(d, n, eff, alpha, deff, sims=20000):
    """normal test on the paired mean; spread as observed, mean moved to eff"""
    x = d[rng.integers(0, len(d), (sims, n))] - d.mean() + eff
    z = x.mean(1) / (x.std(1, ddof=1) / np.sqrt(n) * np.sqrt(deff)); 
    # deff also widens the sampling distribution of the mean
    z = (z * np.sqrt(deff) - eff / (d.std() / np.sqrt(n))) + eff / (d.std() / np.sqrt(n) * np.sqrt(deff))
    return float((np.abs(z) > Z[alpha]).mean())
res = {}
for name, d in (("A reranker - hybrid", dif(hr, hy)), ("B repeated search - reranker", dif(ag, hr))):
    r = {"old_n": len(d), "old_effect_pp": round(100*d.mean(), 1), "sd_pp": round(100*d.std(ddof=1), 1), "power": {}}
    for deff in (1.0, 1.25):
        r["mde80_pp_deff%.2f" % deff] = {a: round(100*(z+.8416)*d.std(ddof=1)*np.sqrt(deff/300), 1) for a, z in Z.items()}
    for eff in (.03, .05, .07, .09):
        r["power"]["%d pp" % (100*eff)] = {a: round(power(d, 300, eff, a, 1.25), 2) for a in Z}
    res[name] = r
# swap experiment: accuracy by completeness in the old test, single run
for arm in ("HYBRID_6000", "HR_6000"):
    c = [cells[(arm, q)] for q in Q]; ok = [x for x in c if x["lo"] == x["hi"]]
    f = lambda t: [x["lo"] for x in ok if (x["reach"] == "complete") == t]
    res["swap basis "+arm] = {"complete": [sum(f(True)), len(f(True))], "incomplete": [sum(f(False)), len(f(False))]}
# smallest detectable effect if a paired swap changed answers with the largest plausible spread (SD 0.6), two of three tests' alpha
for nm, n in (("ADD", 75), ("REMOVE", 195)):
    res["swap "+nm] = {"assumed_built": n, "mde80_pp_sd0.6": round(100*(2.2414+.8416)*.6/np.sqrt(n), 1)}
Path("power.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

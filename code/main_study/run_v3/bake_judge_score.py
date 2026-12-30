import glob, json, collections
import bake_judge as B
from pathlib import Path
rid = {r["meta"]["identity"]["rid"]: k for k, r in B.recs.items()}
def kap(p):
    n = len(p); o = sum(a == b for a, b in p)/n; x = sum(a for a, _ in p)/n; y = sum(b for _, b in p)/n; e = x*y+(1-x)*(1-y); return (o-e)/(1-e) if e < 1 else 0
V = {}
for d in sorted(Path("bakeoff/judge").iterdir()):
    if d.is_dir():
        v = {}
        for f in d.glob("s*/verdicts_*.jsonl"):
            for x in B.rd(f): v.setdefault(rid[x["rid"]], x["strict"])
        V[d.name] = v
import j_old; V.update(j_old.get(B))
if __name__ == "__main__":
    for t, v in V.items():
        p = [(v[k], B.cells[k][0]) for k in v if k in B.cells]
        if len(p) < 20: print(t, "only", len(p)); continue
        by = {a: "%d/%d" % (sum(v[k] == B.cells[k][0] for k in v if k[0] == a), sum(k[0] == a for k in v)) for a in B.S}
        print("%-32s n=%d agree %.1f%% kappa %.2f too strict %d too lax %d | %s" % (t, len(p), 100*sum(a == b for a, b in p)/len(p), kap(p), sum(a < b for a, b in p), sum(a > b for a, b in p), " ".join(x.split("_")[0]+" "+y for x, y in by.items())))
    ks = [k for k in B.cells if sum(k in v for v in V.values()) >= 5]; c = collections.Counter()
    for k in ks: c[(B.cells[k][0], sum(v[k] for v in V.values() if k in v), sum(k in v for v in V.values()))] += 1
    print("human, judges saying correct, judges:", sorted(c.items()))

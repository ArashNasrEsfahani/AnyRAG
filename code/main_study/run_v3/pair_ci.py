# Added 2026-12-30 (after the results): bootstrap interval of the scaled-up lead of the agent over HR from the 20 human-scored pairs.
import json,random,collections as C
from pathlib import Path
F=Path(__file__).parent/"final"; J=C.defaultdict(dict); H=json.load(open(F/"human_check3.json",encoding="utf-8"))
for l in open(F/"judge/final.jsonl",encoding="utf-8"):
    x=json.loads(l)
    if "glm" in x["reader"].lower() and x.get("experiment_id")!="swap" and "-AB-" not in x["question_id"] and x["approach"] in("AGENT","HR") and x["replicate"]==0: J[x["question_id"]][x["approach"]]=x["strict"]
d=[v["AGENT"]-v["HR"] for v in J.values() if len(v)==2 and None not in v.values()]
print(C.Counter(d),len(d)); random.seed(0); out={}
f=lambda D,p,m:100*(D.count(1)*sum(p)/len(p)+D.count(-1)*sum(m)/len(m))/len(D)
for r in("round1","final"):
    g=C.defaultdict(list)
    for k,n in H[r]["pair AGENT-HR"].items():
        if k.startswith("panel"): a,b=k.split(); g[a]+=[int(b[5:])]*n
    p,m=g["panel+1"],g["panel-1"]
    b=sorted(f(random.choices(d,k=len(d)),random.choices(p,k=len(p)),random.choices(m,k=len(m))) for _ in range(10000))
    out[r]=[round(f(d,p,m),1),round(b[250],1),round(b[9749],1)]
print(out); json.dump(out,open(F/"pair_ci.json","w"))

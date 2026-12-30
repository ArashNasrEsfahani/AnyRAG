import json,random,collections
qs=[json.loads(l) for l in open("../datasets_v2/test_freeze/questions/test_v2judge_all.jsonl",encoding="utf-8")]
r=random.Random(20261225); by=collections.defaultdict(list); out={}
for q in qs:
    if q["meta"]["v2"]["answerable"]: by[q["pool_id"]].append(q)
for p,L in by.items():
    L.sort(key=lambda q:q["id"]); t=collections.defaultdict(list)
    for q in L: t[q["meta"]["v2"]["tier"]].append(q["id"])
    for v in t.values(): r.shuffle(v)
    k=[]
    while len(k)<8:
        for v in t.values():
            if v and len(k)<8: k.append(v.pop())
    out[p]=sorted(k)
json.dump(out,open("bakeoff/agent/ids.json","w"),indent=1); print({p:len(v) for p,v in out.items()})
R=[json.loads(l) for l in open("../posthoc_2026-11/S9_gpu/runs/HYBRID_AGENT/test/runs_HYBRID_AGENT.jsonl",encoding="utf-8")]
I={i for v in out.values() for i in v}; print("saved GLM agent answers for these",len({x["question_id"] for x in R if x["question_id"] in I and not x.get("error")}), [k for k in R[0]][:30])

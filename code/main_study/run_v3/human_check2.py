"""Both rounds. Final human score = second look for the 43 disputed answers, first round for the rest. The second look covered only disputed answers and was
AI-assisted, so agreement after it can only rise: report round 1 as the agreement figure."""
import json,re,collections
from pathlib import Path
src=Path("human_check.py").read_text(encoding="utf-8"); exec(src[:src.index('H={n:')])
D2=json.load(open("human/second_look.json",encoding="utf-8"))["scores"]; ids=json.load(open("human/round2_key.json"))["disputed"]
h=open("human/second_look.html",encoding="utf-8").read(); i=h.index("const D=")+8; P2={x["id"]:x for x in json.JSONDecoder().raw_decode(h[i:])[0]}
assert set(ids)==set(D2)==set(P2),(len(D2),set(ids)^set(D2))
assert all(len(r["p"])==len(P2[k]["r"]) and None not in r["p"] and r["f"] is not None for k,r in D2.items())
r2={k:int(all(r["p"]) and r["f"]==0) for k,r in D2.items()}; r1={k:int(v=="right") for k,v in S.items()}; fi={**r1,**r2}
pan={k:fin[L[0][3]]["strict"] for k,L in K.items()}
print("round 2: right",sum(r2.values()),"of",len(r2),"changed",sum(r2[k]!=r1[k] for k in r2)); print(collections.Counter((S[k],"panel",pan[k],"-> r2",r2[k]) for k in r2))
print("points missed",sum(0 in r["p"] for r in D2.values()),"false claim",sum(r["f"] for r in D2.values())); print("NOT_FOUND answers kept right",[k for k in r2 if r2[k] and "NOT_FOUND" in P2[k]["a"]])
print("all-yes check",collections.Counter((tuple(r["p"]),r["f"]) for r in D2.values()).most_common(8))
out={}
for n,H in (("round1",r1),("final",fi)):
    P=[(H[x],fin[rid]["strict"],a,s,q[fin[rid]["question_id"]]["language"]) for p,a,s,rid,x in rows if p=="random"]
    out[n]={"random":summ([x[:2] for x in P])}
    for j,g in ((2,("glm","claude")),(4,("fa","en"))):
        for v in g: out[n][v]=summ([x[:2] for x in P if x[j]==v])
    for pr,(a,b) in (("pair HR-HYBRID",("HR","HYBRID")),("pair AGENT-HR",("AGENT","HR"))):
        d=collections.defaultdict(dict)
        for p,_,s,rid,x in rows:
            if p==pr: d[fin[rid]["question_id"]][s]=(H[x],fin[rid]["strict"])
        out[n][pr]=dict(collections.Counter("panel%+d human%+d"%(x[a][1]-x[b][1],x[a][0]-x[b][0]) for x in d.values()),right_a=sum(x[a][0] for x in d.values()),right_b=sum(x[b][0] for x in d.values()))
out["changed"]={k:[r1[k],r2[k],pan[k]] for k in r2 if r1[k]!=r2[k]}
json.dump(out,open("final/human_check2.json","w"),indent=1)
for n in ("round1","final"):
    for k,v in out[n].items(): print(n,k,v)
print("kept against panel",[(k,L[0][1:3]) for k,L in K.items() if k in r2 and r2[k]!=pan[k] for L in [L]])

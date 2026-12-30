"""Two judges score everything, a third only settles disagreements (same result as a majority of three)."""
import json,itertools,collections
import bake_judge_score as S, bake_judge as B
N={tuple(k):v for k,v in json.load(open("rescore/new_labels.json"))}
T={k:int(N[k]=="right") if k in N else B.cells[k][0] for k in B.cells if N.get(k)!="unsure"}
# USD per answer, measured in the trial; Claude at list price from mean tokens, half price in batches
OR={"deepseek-v4.1-flash-1214_low":.0602/116,"gemini-3.7-flash_low":.2754/120,"gpt-6.1-terra_low":.3732/120,"gpt-6-luna_low":.0474/120}
CL={"claude-haiku-5-5_low":(2623*.1+501*.5)/2e6,"claude-opus-5-6_low":(2617*4+429*20)/2e6,"claude-sonnet-5-6_low":(2617*2+502*10)/2e6}
co=lambda n:"claude" if "claude" in n else "openai" if "gpt" in n else n.split("-")[0]
rows=[]
for a,b in itertools.combinations(list(OR)+list(CL),2):
    for c in list(OR)+list(CL):
        if len({co(a),co(b),co(c)})<3: continue
        ks=[k for k in T if all(k in S.V[n] for n in (a,b,c))]; dis=[k for k in ks if S.V[a][k]!=S.V[b][k]]
        v=[(S.V[a][k] if S.V[a][k]==S.V[b][k] else S.V[c][k],T[k]) for k in ks]; d=len(dis)/len(ks); o=u=0
        for n,w in ((a,1),(b,1),(c,d)): o+=w*OR.get(n,0); u+=w*CL.get(n,0)
        rows.append((S.kap(v),sum(x==y for x,y in v)/len(v),sum(x<y for x,y in v),sum(x>y for x,y in v),d,5000*o,5000*u,[n.replace("_low","") for n in (a,b)],c.replace("_low","")))
for r in sorted(rows,key=lambda r:(-round(r[0],2),r[5])):
    if r[5]<=3.2 and r[6]<=45: print("kappa %.2f agree %.3f strict %d lax %d disagree %.2f | per 5000: OpenRouter $%.2f Claude $%.2f | %s then %s"%(r[0],r[1],r[2],r[3],r[4],r[5],r[6],"+".join(r[7]),r[8]))

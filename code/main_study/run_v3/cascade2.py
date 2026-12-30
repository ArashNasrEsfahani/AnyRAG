import json,random
import bake_judge_score as S, bake_judge as B
N={tuple(k):v for k,v in json.load(open("rescore/new_labels.json"))}
T={k:int(N[k]=="right") if k in N else B.cells[k][0] for k in B.cells if N.get(k)!="unsure"}
g={k.split("_low")[0]:v for k,v in S.V.items()}; ds,op,so,ha,lu,ge=[g[x] for x in("deepseek-v4.1-flash-1214","claude-opus-5-6","claude-sonnet-5-6","claude-haiku-5-5","gpt-6-luna","gemini-3.7-flash")]
K=[k for k in T if all(k in x for x in(ds,op,so,ha,lu,ge))]
m=lambda a,b,c:lambda k:int(a[k]+b[k]+c[k]>=2)
R={"deepseek alone":(lambda k:ds[k],0),"opus alone":(lambda k:op[k],1),"gemini alone":(lambda k:ge[k],0),"DS+Opus, Gemini settles":(m(ds,op,ge),1),
"DS+Haiku, Opus settles":(m(ds,ha,op),lambda k:ds[k]!=ha[k]),"DS+Luna, Opus settles":(m(ds,lu,op),lambda k:ds[k]!=lu[k]),"DS+Haiku, Gemini settles":(m(ds,ha,ge),0),"DS+Sonnet, Gemini settles":(m(ds,so,ge),0),
"DS, Opus rechecks its rejections":(lambda k:max(ds[k],op[k]),lambda k:not ds[k])}
r=random.Random(0); Qs=sorted({k[1] for k in K})
for n,(f,u) in R.items():
    p=[(f(k),T[k]) for k in K]; o=sum(u(k) for k in K)/len(K) if callable(u) else u; bs=[]
    for _ in range(1000):
        c={}; 
        for q in r.choices(Qs,k=len(Qs)): c[q]=c.get(q,0)+1
        P=[x for k,x in zip(K,p) for _ in range(c.get(k[1],0))]; bs.append(S.kap(P))
    bs.sort(); print("%-34s n=%d agree %.1f%% kappa %.2f [%.2f, %.2f] strict %d lax %d | Opus reads %.0f%%"%(n,len(K),100*sum(a==b for a,b in p)/len(p),S.kap(p),bs[25],bs[975],sum(a<b for a,b in p),sum(a>b for a,b in p),100*o))

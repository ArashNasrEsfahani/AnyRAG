import json,collections,random
import bake_judge_score as S, bake_judge as B
from pathlib import Path
R=json.load(open("rescore/results.json",encoding="utf-8"))["scores"]; K=json.load(open("rescore/key.json"))
print("\nscored",len(R),"of",len(K),collections.Counter(R.values()))
new={tuple(k):R[i] for i,ks in K.items() if i in R for k in ks}
print("old human -> new:",collections.Counter(("old right" if B.cells[k][0] else "old wrong",v) for k,v in new.items()))
json.dump([[list(k),v] for k,v in new.items()],open("rescore/new_labels.json","w"))
ok={k:int(v=="right") for k,v in new.items() if v!="unsure"}
# truth for all 120: new label where rescored, otherwise the old label (there judges and human already agreed)
full={k:ok.get(k,B.cells[k][0]) for k in B.cells if new.get(k)!="unsure"}
def line(n,v,T):
    p=[(v[k],T[k]) for k in T if k in v]
    if len(p)<20: return
    print("  %-30s n=%d agree %.1f%% kappa %.2f too strict %d too lax %d"%(n,len(p),100*sum(a==b for a,b in p)/len(p),S.kap(p),sum(a<b for a,b in p),sum(a>b for a,b in p)))
for name,T in (("RESCORED ANSWERS ONLY",ok),("ALL 120, corrected",full)):
    print(name,len(T),"right",sum(T.values()))
    for n,v in S.V.items(): line(n,v,T)
import itertools
new6=[n for n in S.V if not n.startswith("OLD")]; out=[]
for c in itertools.combinations(new6,3):
    v={k:int(sum(S.V[n][k] for n in c)>=2) for k in full if all(k in S.V[n] for n in c)}; p=[(v[k],full[k]) for k in v]; out.append((S.kap(p),len(p),sum(a==b for a,b in p)/len(p),sum(a<b for a,b in p),sum(a>b for a,b in p),c))
print("best majorities of three:"); [print("  kappa %.2f n=%d agree %.3f strict %d lax %d %s"%(x[0],x[1],x[2],x[3],x[4],[y.replace("_low","") for y in x[5]])) for x in sorted(out,reverse=True)[:8]]
by=collections.defaultdict(lambda:[0,0,0])
for k in full: b=by[k[0]]; b[0]+=B.cells[k][0]; b[1]+=full[k]; b[2]+=1
print("old human right -> corrected, per system:",{k:tuple(v) for k,v in by.items()})

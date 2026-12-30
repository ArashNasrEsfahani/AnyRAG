import json,collections
import bake_judge_score as S, bake_judge as B
N={tuple(k):v for k,v in json.load(open("rescore/new_labels.json"))}
sh=lambda k:(lambda v:sum(v)/len(v))([x[k] for x in S.V.values() if k in x])
D={k for k in N if abs(sh(k)-B.cells[k][0])>=.3}
for t,ks in (("disputed",D),("controls",set(N)-D)): print(t,len(ks),collections.Counter((B.cells[k][0],N[k]) for k in ks))
for t,f in (("fa",lambda k:"-fa-" in k[1]),("en",lambda k:"-en-" in k[1])): print(t,"old right",sum(B.cells[k][0] for k in N if f(k)),"now right",sum(N[k]=="right" for k in N if f(k)),"of",sum(map(f,N)))
g=collections.defaultdict(set)
for k,v in N.items(): g[k[1]].add(v)
print("questions with one label for all answers",sum(len(v)==1 for v in g.values()),"of",len(g))

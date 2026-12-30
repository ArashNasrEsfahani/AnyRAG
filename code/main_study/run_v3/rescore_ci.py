import json,random,io,contextlib
from collections import defaultdict
with contextlib.redirect_stdout(io.StringIO()): exec(open("rescore_paper.py",encoding="utf-8").read())
src=open("D:/RAG Paper/paper/analysis/revision_stats.py",encoding="utf-8").read(); i=src.index("def boot_mean"); j=src.index("\ndef ",i+5); N_BOOT,SEED=10000,0; exec(src[i:j])
QR={}
for l in open("../datasets_v2/test_freeze/questions/test_v2judge_all.jsonl",encoding="utf-8"):
    d=json.loads(l); QR[d["id"]]=d["meta"]["v2"]
par={}
def find(x):
    par.setdefault(x,x)
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
cons={q:sorted(set(QR[q]["source_family"].split("+"))) for q in A}
for q in A:
    for o in cons[q][1:]: par[find(o)]=find(cons[q][0])
comp=[find(cons[q][0]) for q in A]; print("groups",len(set(comp)))
for b,a in (("LEX5B_6000","HYBRID_6000"),("LEX5B_6000","HR_6000"),("SETR_6000","LEX5B_6000"),("HR_6000","HYBRID_6000"),("SETR_6000","HYBRID_6000"),("SETR_6000","HR_6000")):
    for t,f in (("old",lambda a,q:P[a][q][0]),("new",lambda a,q:C[a,q])):
        d=[f(b,q)-f(a,q) for q in A]; print(t,b,a,"net",sum(d),"%.1f"%(100*sum(d)/90),boot_mean(d),boot_mean(d,comp))

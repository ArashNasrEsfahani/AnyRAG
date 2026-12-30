"""Old test, merged scores at 6,000 characters, after the rescoring of 2026-12-25. Same rule as before: a reviewed answer takes the human verdict
('partly' = wrong, as 'half correct' was), 'unsure' keeps the first judge's verdict, all other answers keep the first judge's verdict."""
import json, itertools
from math import comb
s=json.load(open("../datasets_v2/test_run/test_results_human_sym.json",encoding="utf-8")); P=s["per_question_glm_6000_sym"]
MA={(c["arm"],c["q"]):c["machine"] for c in s["agreement_cells"]}; new={tuple(k):v for k,v in json.load(open("rescore/new_labels.json"))}
C={}; ch=[]
for a,d in P.items():
    for q,v in d.items():
        x=v[0]; k=(a,q)
        if k in new:
            y=MA.get(k) if new[k]=="unsure" else int(new[k]=="right")
            if y is None: print("unresolved",k); y=x
            if y!=x: ch.append((a,q,x,y,new[k]))
            x=y
        C[k]=x
A=[q for q in P["HYBRID_6000"] if "-AB-" not in q]; print("answerable",len(A),"changed",len(ch)); [print("  ",c) for c in ch]
arms=["HYBRID_6000","HR_6000","LEX5B_6000","SETR_6000"]
print("before",{a:sum(P[a][q][0] for q in A) for a in arms}); print("after ",{a:sum(C[a,q] for q in A) for a in arms}); pv={}
for a,b in itertools.combinations(arms,2):
    for t,f in (("before",lambda a,q:P[a][q][0]),("after",lambda a,q:C[a,q])):
        w=sum(f(b,q)>f(a,q) for q in A); l=sum(f(b,q)<f(a,q) for q in A); n=w+l; p=min(1,2*sum(comb(n,i) for i in range(max(w,l),n+1))/2**n); pv[t,b,a]=p; print("%-7s %s over %s +%d -%d p=%.3f"%(t,b,a,w,l,p))
p1,p2=pv["after","LEX5B_6000","HYBRID_6000"],pv["after","LEX5B_6000","HR_6000"]; print("Holm, two primary pairs:",min(1,2*min(p1,p2)),max(min(1,2*min(p1,p2)),max(p1,p2)))
r=[k for k in C if P[k[0]][k[1]][2].startswith("human_")]; print("reviewed",len(r)); 
H={k:C[k] for k in r}; m=[(MA[k],H[k]) for k in r if k in MA and MA[k] is not None]; print("first judge against corrected labels: n",len(m),"agree",sum(x==y for x,y in m),"judge strict",sum(x<y for x,y in m),"judge lax",sum(x>y for x,y in m))
for l in ("fa","en"): print(l,{a:sum(C[a,q] for q in A if "-%s-"%l in q) for a in arms})

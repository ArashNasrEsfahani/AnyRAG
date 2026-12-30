import sys,io,contextlib,json
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("rescore_paper.py",encoding="utf-8").read())
    import bake_judge_score as S
sys.path.insert(0,"D:/RAG Paper/paper/analysis")
R=[k for k in r]
lab={k:(None if new.get(k)=="unsure" else C[k]) for k in R}
J={n:v for n,v in S.V.items() if n.startswith("OLD")}
for a in arms+[None]:
    o=[]
    for n,v in J.items():
        p=[(v[k],lab[k]) for k in R if (a is None or k[0]==a) and k in v and lab[k] is not None]; o.append("%s agree %d/%d strict %d lax %d"%(n,sum(x==y for x,y in p),len(p),sum(x<y for x,y in p),sum(x>y for x,y in p)))
    nc=sum(1 for k in R if (a is None or k[0]==a) and (k not in J["OLD gpt-oss-120b"] or lab[k] is None)); print(a,o,"n.c. J1",nc)
json.dump({a+"|"+q:C[a,q] for a in arms for q in A},open("rescore/merged_corrected.json","w"),indent=0)

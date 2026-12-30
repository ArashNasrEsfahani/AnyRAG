"""Human scores against the judge panel. Written 2026-12-27 after the scores arrived. 'right' = correct; 'partly' and 'wrong' = not correct (the judges' strict rule);
lenient = partly also correct. random part = judge error; pairs = is the panel biased towards a system; open = answers without a verdict."""
import json, collections, random
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
S=json.load(open("human/answer_scores.json",encoding="utf-8"))["scores"]; K=json.load(open("human/key.json",encoding="utf-8")); fin={x["rid"]:x for x in rd("final/judge/final.jsonl")}
q={x["id"]:x["meta"]["v2"] for x in rd("questions/v3_all.jsonl")}
assert set(S)==set(K); R=random.Random(1); out={}
def kap(P):
    n=len(P); a=sum(h==j for h,j in P)/n; h=sum(x for x,_ in P)/n; j=sum(y for _,y in P)/n; e=h*j+(1-h)*(1-j); return (a-e)/(1-e) if e<1 else None
def ci(P,f,B=5000):
    v=sorted(x for x in (f([P[R.randrange(len(P))] for _ in P]) for _ in range(B)) if x is not None); return [round(v[int(.025*len(v))],3),round(v[int(.975*len(v))],3)]
def summ(P):
    c=collections.Counter(P); ag=lambda P:sum(h==j for h,j in P)/len(P); d=lambda P:sum(j-h for h,j in P)/len(P)
    return dict(n=len(P),agree=round(ag(P),3),agree_ci=ci(P,ag),kappa=round(kap(P) or 0,3),kappa_ci=ci(P,kap),human=round(sum(h for h,_ in P)/len(P),3),judge=round(sum(j for _,j in P)/len(P),3),judge_minus_human_ci=ci(P,d),both=c[1,1],neither=c[0,0],only_human=c[1,0],only_judge=c[0,1])
rows=[(p,r[1],r[2],r[3],h) for h,L in K.items() for r in L for p in [r[0]]]
H={n:{h:int(v in ok) for h,v in S.items()} for n,ok in (("strict",("right",)),("lenient",("right","partly")))}
print("rows",collections.Counter(r[0] for r in rows)); print("labels random",collections.Counter(S[r[4]] for r in rows if r[0]=="random"))
for n in H:
    P=[(H[n][h],fin[rid]["strict"],a,s,q[fin[rid]["question_id"]]["language"]) for p,a,s,rid,h in rows if p=="random"]
    out[n]={"random":summ([x[:2] for x in P])}
    for i,g in ((2,("glm","claude")),(4,("fa","en")),(3,("HYBRID","HR","AGENT"))):
        for v in g: out[n]["random "+v]=summ([x[:2] for x in P if x[i]==v])
    for pr,(a,b) in (("pair HR-HYBRID",("HR","HYBRID")),("pair AGENT-HR",("AGENT","HR"))):
        d=collections.defaultdict(dict)
        for p,_,s,rid,h in rows:
            if p==pr: d[fin[rid]["question_id"]][s]=(H[n][h],fin[rid]["strict"])
        D=list(d.values()); hd=[x[a][0]-x[b][0] for x in D]; jd=[x[a][1]-x[b][1] for x in D]
        out[n][pr]=dict(n=len(D),judge_for_a=jd.count(1),judge_for_b=jd.count(-1),human_a=hd.count(1),human_b=hd.count(-1),human_tie=hd.count(0),same_direction=sum(x==y for x,y in zip(hd,jd)),reversed=sum(x==-y and x!=0 for x,y in zip(hd,jd)),right_a=sum(x[a][0] for x in D),right_b=sum(x[b][0] for x in D),cross=dict(collections.Counter("j%+d h%+d"%(y,x) for x,y in zip(hd,jd))))
out["open"]=[(a,s,rid,S[h],fin[rid]["votes"]) for p,a,s,rid,h in rows if p=="open"]
out["disagree_random"]=[(h,a,s,S[h],fin[rid]["strict"],list(fin[rid]["votes"].values())) for p,a,s,rid,h in rows if p=="random" and H["strict"][h]!=fin[rid]["strict"]]
json.dump(out,open("final/human_check.json","w"),indent=1)
for n in H:
    for k,v in out[n].items(): print(n,k,v)
print(collections.Counter((a,s,v) for a,s,_,v,_ in out["open"])); [print(x) for x in out["disagree_random"]]

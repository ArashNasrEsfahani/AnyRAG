"""Progress of the full runs: per cent, per collection, per system, speed, time left."""
import json, collections, datetime as dt, re
from pathlib import Path
H=Path(__file__).resolve().parent; rd=lambda p:[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()] if p.exists() else []
n=collections.Counter(json.loads(l)["pool_id"] for l in open(H/"questions/v3_all.jsonl",encoding="utf-8"))
A=[("glm","HYBRID",2),("glm","HR",2),("glm","AGENT",2),("glm","HR15500",1),("glm","SETR",1),("glm","LEX5B",1),("sonnet","AGENT",1)]
done=collections.Counter(); sysd=collections.Counter(); bad=0
for d,x,k in A:
    for p in n:
        R=rd(H/"final"/d/f"{x}_{p}.jsonl"); ok={(r["question_id"],r["replicate"]) for r in R if not r["error"]}; bad+=len({(r["question_id"],r["replicate"]) for r in R if r["error"]}-ok)
        done[p]+=len(ok); sysd[d,x]+=len(ok)
T=sum(n.values())*10; D=sum(done.values()); print("TOTAL %d/%d = %.1f%%, open errors %d"%(D,T,100*D/T,bad))
for p in ("LAW-fa","LAW-en","RPT-fa","BOOK-fa","BOOK-en","RPT-en"): print("  %-8s %d/%d = %.0f%%"%(p,done[p],n[p]*10,10*done[p]/n[p]))
for d,x,k in A: print("  %s %s %d/%d = %.0f%%"%(d,x,sysd[d,x],322*k,100*sysd[d,x]/322/k))
F=H/"progress.jsonl"; now=dt.datetime.now().timestamp(); old=rd(F); open(F,"a").write(json.dumps([now,D])+"\n")
old=[o for o in old if now-o[0]>300] or [[dt.datetime(2026,12,25,16,13,35).timestamp(),0]]
o=old[-1]; v=(D-o[1])/((now-o[0])/60); print("speed %.1f/min since %.0f min ago, left %.1f h"%(v,(now-o[0])/60,(T-D)/v/60 if v else -1))

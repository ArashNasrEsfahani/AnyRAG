"""Copies collections whose planned runs are all finished to final/ready. Prints the number of new ones."""
import collections, json, shutil
from pathlib import Path
from offline import counts
H=Path(__file__).resolve().parent; rd=lambda f:[json.loads(l) for l in open(f,encoding="utf-8") if l.strip()] if f.exists() else []
A=[("glm",x,k) for x,k in (("HYBRID",2),("HR",2),("AGENT",2),("HR15500",1),("SETR",1),("LEX5B",1))]+[("sonnet","AGENT",1)]; new=0
for p in ("LAW-fa","LAW-en","RPT-fa","BOOK-fa","BOOK-en","RPT-en"):
    if (H/"final/ready/sonnet"/("AGENT_%s.jsonl"%p)).exists(): continue
    ids=[q["id"] for q in rd(H/"questions"/("v3_%s.jsonl"%p))]; ok=True
    for d,x,k in A:
        st=collections.defaultdict(list)
        for r in rd(H/"final"/d/("%s_%s.jsonl"%(x,p))): st[r["question_id"],r["replicate"]].append(r["error"])
        if any(all(st[i,n]) and sum(map(counts,st[i,n]))<2 for i in ids for n in range(k)): ok=False; break
    if not ok: continue
    for d,x,k in A: (H/"final/ready"/d).mkdir(parents=True,exist_ok=True); shutil.copy2(H/"final"/d/("%s_%s.jsonl"%(x,p)),H/"final/ready"/d)
    new+=1; print("ready",p,flush=True)
raise SystemExit(0 if new else 1)

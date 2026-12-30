import bake_judge_score as S, bake_judge as B, json
from pathlib import Path
rid={r["meta"]["identity"]["rid"]:k for k,r in B.recs.items()}
raw={}
for d in Path("bakeoff/judge").iterdir():
    if d.is_dir():
        for f in d.glob("s*/verdicts_*.jsonl"):
            for x in B.rd(f): raw[(d.name,rid[x["rid"]])]=x
ks=[k for k in B.cells if B.cells[k][0]==1 and sum(k in v for v in S.V.values())>=5 and sum(v.get(k,0) for v in S.V.values())<=1]
print(len(ks),"disputed;", len({k[1] for k in ks}),"questions")
x=next(iter(raw.values())); print({k:(str(v)[:150]) for k,v in x.items()})
seen=set()
for k in ks:
    if k[1] in seen: continue
    seen.add(k[1]); q=B.qs[k[1]]; v=q["meta"]["v2"]; o=raw.get(("claude-opus-5-6_low",k)) or raw.get(("gemini-3.7-flash_low",k)) or raw.get(("gpt-6-luna_low",k))
    print("\n##",k,B.cells[k][1]); print("Q:",v["question"][:330]); print("GOLD:",v["expected_answer"][:420]); print("ANS:",B.recs[k]["answer_text"][:520]); print("JUDGE:",json.dumps({z:o[z] for z in o if z in("reason","requirements","claims","req","verdict","missing","contradiction")},ensure_ascii=False)[:600])
    if len(seen)>=9: break

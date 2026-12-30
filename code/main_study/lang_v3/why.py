"""Why do methods differ between the Persian and English halves of the OLD test? Saved records only, no API. -> why.json
Post hoc and descriptive. A cell unresolved by the judge is left out."""
import json, statistics as st
from pathlib import Path
W=Path(__file__).resolve().parents[1]; P=W/"posthoc_2026-11"
Q={q["id"]:q["meta"]["v2"] for q in map(json.loads,open(W/"datasets_v2/test_freeze/questions/test_v2judge_all.jsonl",encoding="utf-8")) if q["meta"]["v2"]["answerable"]}
C={(c["arm"],c["q"]):c for c in json.loads((P/"S7_analysis/reach.json").read_text(encoding="utf-8"))["per_cell"]}
cb=json.loads((P/"S7_analysis/contam.json").read_text(encoding="utf-8"))
out={}
for L in("fa","en"):
    q=[i for i in Q if Q[i]["language"]==L]; o={}
    o["n"]=len(q)
    o["bundle_items_mean"]=round(st.mean(min(len(b) for b in Q[i]["evidence_bundles"]) for i in q),2)
    ln=lambda i:min(sum(len(e["quote"]) for e in Q[i]["evidence"] if e["id"] in b) for b in Q[i]["evidence_bundles"])
    o["bundle_chars_median"]=st.median(map(ln,q)); o["bundle_chars_mean"]=round(st.mean(map(ln,q)))
    o["docs_mean"]=round(st.mean(min(len({e["doc_id"] for e in Q[i]["evidence"] if e["id"] in b}) for b in Q[i]["evidence_bundles"]) for i in q),2)
    for arm in("HR_6000","LEX5B_6000","SETR_6000","HYBRID_15500","ITER_BM25","GREP_AGENT"):
        r={}
        for nm,ok in(("base_incomplete",lambda c:c["reach"]!="complete"),("base_complete",lambda c:c["reach"]=="complete")):
            s=[i for i in q if ok(C["HYBRID_6000",i])]
            a=[(C["HYBRID_6000",i],C[arm,i]) for i in s]; j=[(x["lo"],y["lo"]) for x,y in a if x["lo"]==x["hi"] and y["lo"]==y["hi"]]
            r[nm]={"n":len(s),"arm_complete":sum(y["reach"]=="complete" for _,y in a),"judged":len(j),"wins":sum(y>x for x,y in j),"losses":sum(y<x for x,y in j)}
        o[arm]=r
    out[L]=o
# same, without questions answered from memory
Path("why.json").write_text(json.dumps(out,indent=1)); print(json.dumps(out)); print(str(cb)[:300], list(cb)[:9])
# ---- hybrid-index agent: completeness of its packs, with the same matcher (added 2026-12-24)
import sys; sys.path.insert(0,str(W/"swap_v3")); import swap as S
runs={r["question_id"]:r for r in map(json.loads,open(P/"S9_gpu/runs/HYBRID_AGENT/test/runs_HYBRID_AGENT.jsonl",encoding="utf-8"))}
bm={r["question_id"]:r for r in map(json.loads,open(P/"S3_agentic/runs/ITER_BM25/test/runs_ITER_BM25.jsonl",encoding="utf-8"))}
def comp(r,v):
    u=r["answer_messages"][1]["content"]
    if not u.startswith("Evidence:"): return False
    return S.complete(S.present(S.parse(S.split_user(u)[0]),[{"id":e["id"],"title":e["doc_title"],"quote":e["quote"]} for e in v["evidence"]]),v["evidence_bundles"])
assert all(comp(bm[i],Q[i])==(C["ITER_BM25",i]["reach"]=="complete") for i in Q)     # matcher check
for L in("fa","en"):
    q=[i for i in Q if Q[i]["language"]==L]; ok={i:comp(runs[i],Q[i]) for i in q}; b={i:C["HYBRID_6000",i]["reach"]=="complete" for i in q}
    out[L]["HYBRID_AGENT"]={"complete":sum(ok.values()),"repaired":[sum(ok[i] and not b[i] for i in q),sum(not b[i] for i in q)],"kept":[sum(ok[i] and b[i] for i in q),sum(b.values())]}
    print(L,out[L]["HYBRID_AGENT"])
Path("why.json").write_text(json.dumps(out,indent=1))

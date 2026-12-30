"""Optional page, 2026-12-30: 11 answers that the authors kept as right although a required point conflicts with the reference. Claude's reason is shown, so this is a
correction step and not independent scoring; it must be described that way."""
import json,re
from pathlib import Path
N={"ebf7961311":"The correct fine is EUR 700,000 (7%). The answer says EUR 100,000 (1%).",
"9c76e712f4":"The source says the Anjoman-e Ma'aref STOPPED supporting the school. The answer says it took the support on.",
"a5dae0e64a":"The law gives a fine of 10,000 rials for not filing (Article 139). The answer says no specific fine is mentioned.",
"ab6fdf5f76":"Point 3, the penalty, is NOT_FOUND in the answer.",
"7f37578f9c":"The Data Act does define 'consumer'. The answer says it does not define it in this way.",
"f326092f07":"The source lists the presidency first in Article 982. The answer says it is not explicitly in the list.",
"f6e8b8d258":"Paine would use the unoccupied land for the debt. The answer speaks of selling the fleet and replacing paper money.",
"36d1da4a5b":"The answer does not mention the drunken night of fighting at Carlisle (point 2). It only says they received the rum.",
"c7f96bcde9":"The answer does not mention the drunken night of fighting at Carlisle (point 2). It only says rum was promised.",
"ec152cffcb":"The rumour is that Heydar Khan had Abbas Agha killed to keep the secret. The answer gives other rumours about who ordered Atabak's killing.",
"1cb943bd4f":"The answer does not say that Mahan was FIRST in the list for INTERNATIONAL flights (point 2)."}
h=Path("human/second_look.html").read_text(encoding="utf-8"); i=h.index("const D=")+8; D,n=json.JSONDecoder().raw_decode(h[i:]); R=json.load(open("human/second_look.json",encoding="utf-8"))["scores"]
I=[dict(d,n=N[d["id"]]) for d in D if d["id"] in N]; assert len(I)==len(N)==11 and all(all(R[k]["p"]) and not R[k]["f"] for k in N)
h=h[:i]+json.dumps(I,ensure_ascii=False).replace("</","<\\/")+h[i+n:]
for a,b in (("anyrag_round2_v1","anyrag_round3_v1"),("'second_look.json'","'third_look.json'"),("<title>Second look","<title>Third look"),("<h3>Does the answer say each of these?</h3>","<h3>Why Claude asks again</h3><div class=c dir=ltr>${E(d.n)}</div><h3>Does the answer say each of these?</h3>")): assert h.count(a)==1,a; h=h.replace(a,b)
Path("human/third_look.html").write_text(h,encoding="utf-8"); Path("human/round3_ids.json").write_text(json.dumps(N,ensure_ascii=False,indent=1),encoding="utf-8"); print(len(I))
import collections; K=json.load(open("human/key.json")); print(collections.Counter(x[0] for k in N for x in K[k]))

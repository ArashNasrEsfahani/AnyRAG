"""Second look, 2026-12-27. Added after the first human scores: every answer where the human score and the panel differ (random and pair samples).
The page shows no earlier score. Scoring is per required point plus false claims.
Reason: some first-round 'right' answers state NOT_FOUND for a required point. Both rounds are kept and reported."""
import json, random, hashlib
from pathlib import Path
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
K=json.load(open("human/key.json",encoding="utf-8")); S=json.load(open("human/answer_scores.json",encoding="utf-8"))["scores"]; fin={x["rid"]:x for x in rd("final/judge/final.jsonl")}
h=open("human/score_answers.html",encoding="utf-8").read(); i=h.index("const D=")+8; D={x["id"]:x for x in json.JSONDecoder().raw_decode(h[i:])[0]}
dis,same=[],[]
for k,L in K.items():
    L=[r for r in L if r[0]!="open"]
    if not L: continue
    (dis if any(fin[r[3]]["strict"]!=int(S[k]=="right") for r in L) else same).append(k)
R=random.Random(20261227); con=[]  # 24 undisputed controls removed, 2026-12-27
ids=sorted(dis+con); R.shuffle(ids)
print("disputed",len(dis),"undisputed",len(same),"controls",len(con),"control labels",[S[c] for c in con].count("right"),"right; NOT_FOUND inside a first-round right:",sum(S[k]=="right" and "NOT_FOUND" in D[k]["a"] for k in S))
Path("human/round2_key.json").write_text(json.dumps({"disputed":dis,"control":con}),encoding="utf-8")
from round2_marks import spans
items=[]; bad=[]
for k in ids: m,b=spans(k,D[k]["a"],len(D[k]["r"])); bad+=b; items.append(dict(D[k],m=m)); long=[x for x in m if x[1]-x[0]>420]; print("long",k,[(x[1]-x[0],x[2]) for x in long]) if long else None
print("bad",len(bad),*bad,sep="\n"); assert not bad
T='''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Second look</title><style>
body{font:17px/1.6 Segoe UI,Tahoma,sans-serif;margin:0;background:#f4f5f7;color:#1c2330}main{max-width:900px;margin:auto;padding:16px 16px 110px}
.c{background:#fff;border:1px solid #d9dde4;border-radius:8px;padding:12px 16px;margin:10px 0;white-space:pre-wrap;overflow-wrap:anywhere}h3{margin:16px 0 4px;font-size:15px;color:#52607a}
.r{display:flex;gap:8px;align-items:flex-start;background:#fff;border:1px solid #d9dde4;border-radius:8px;padding:10px 14px;margin:6px 0}.r>span{flex:1}button{font:inherit;padding:6px 12px;border:1px solid #aab3c2;border-radius:6px;background:#fff;color:#1c2330;cursor:pointer}
button.y{background:#1f7a4d;color:#fff}button.n{background:#b3372f;color:#fff}nav{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #d9dde4;padding:10px;text-align:center}#v{font-weight:600}mark{color:inherit;border-radius:3px;padding:1px 0}.h0{background:#ffe58a}.h1{background:#a9e5bb}.h2{background:#b5d6ff}.h3{background:#f5bde0}.h4{background:#ffc99a}.b{flex:none!important;min-width:26px;text-align:center;border-radius:4px}.r small{display:block;color:#8a4b00}sup{font-weight:700;font-size:11px}.off mark{background:none}.off sup{display:none}</style>
<main><p id=p></p><div id=x></div></main><nav><span id=v></span> &nbsp; <button onclick=go(-1)>Back</button> <button onclick=go(1)>Next</button> <button onclick=nx()>Next open one</button> <button onclick=save()>Save file</button></nav><script>
const D=__D__;const K='anyrag_round2_v1';let R=JSON.parse(localStorage.getItem(K)||'{}'),i=Math.max(0,D.findIndex(d=>!done(d)));
function done(d){const r=R[d.id];return !!r&&d.r.every((_,j)=>r.p[j]!=null)&&r.f!=null}
const E=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;');
function verdict(d){if(!done(d))return 'not finished';const r=R[d.id];return r.p.every(x=>x==1)&&r.f==0?'counts as RIGHT':'counts as NOT right'}
function set(a,j,v){const d=D[i],r=R[d.id]=R[d.id]||{p:d.r.map(()=>null),f:null};if(a=='p')r.p[j]=v;else r.f=v;localStorage.setItem(K,JSON.stringify(R));draw()}
let off=false;function H(d){let o=Array(d.a.length).fill(-1);d.m.forEach(([s,e,j])=>{for(let k=s;k<e;k++)if(o[k]<0)o[k]=j});let h='',k=0;while(k<o.length){let e=k;while(e<o.length&&o[e]==o[k])e++;const t=E(d.a.slice(k,e));h+=o[k]<0?t:`<mark class=h${o[k]}>${t}<sup>${o[k]+1}</sup></mark>`;k=e}return h}
function draw(){const d=D[i],r=R[d.id]||{p:[],f:null},t='dir='+(d.l=='fa'?'rtl':'ltr');document.getElementById('p').textContent=`Answer ${i+1} of ${D.length} · finished ${D.filter(done).length}`;
document.getElementById('x').innerHTML=`<h3>Question</h3><div class=c ${t}>${E(d.q)}</div><h3>Answer to check</h3><p style="margin:4px 0">Marked: the closest passage Claude found for each point below. A mark does not mean it is correct. <button onclick="off=!off;draw()">${off?'Show':'Hide'} marks</button></p><div class="c${off?' off':''}" ${t}>${H(d)}</div><h3>Does the answer say each of these?</h3>`+d.r.map((q,j)=>`<div class=r><span class="b h${j}">${j+1}</span><span dir=auto>${E(q)}${d.m.some(x=>x[2]==j)?'':'<small dir=ltr>No passage marked: check the whole answer.</small>'}</span><button class="${r.p[j]===1?'y':''}" onclick="set('p',${j},1)">Yes</button><button class="${r.p[j]===0?'n':''}" onclick="set('p',${j},0)">No</button></div>`).join('')+`<h3>Does the answer say anything false, or contradict itself?</h3><div class=r><span>Check the unmarked text for this too. Extra details that are true are fine.</span><button class="${r.f===0?'y':''}" onclick="set('f',0,0)">No</button><button class="${r.f===1?'n':''}" onclick="set('f',0,1)">Yes</button></div><h3>Correct answer</h3><div class=c ${t}>${E(d.g)}</div><details><summary>Source text</summary>${d.e.map(e=>`<div class=c dir=auto><small>${E(e[0])}</small>\\n${E(e[1])}</div>`).join('')}</details>`;
document.getElementById('v').textContent=verdict(d)}
function go(n){i=Math.min(D.length-1,Math.max(0,i+n));draw();scrollTo(0,0)}function nx(){const j=D.findIndex(d=>!done(d));if(j>=0){i=j;draw();scrollTo(0,0)}}
function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({page:K,scores:R})],{type:'application/json'}));a.download='second_look.json';a.click()}
draw()</script>'''
Path("human/second_look.html").write_text(T.replace("__D__",json.dumps(items,ensure_ascii=False).replace("</","<\\/")),encoding="utf-8"); print("on page",len(items))

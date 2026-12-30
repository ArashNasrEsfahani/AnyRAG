"""Blind page: OLD answers where the old human score and the judges disagree, or the judges split, mixed with undisputed controls."""
import json, random, html, hashlib
import bake_judge_score as S, bake_judge as B
def share(k): v=[x[k] for x in S.V.values() if k in x]; return sum(v)/len(v)
D=[k for k in B.cells if abs(share(k)-B.cells[k][0])>=.3]; C=[k for k in B.cells if k not in D]
r=random.Random(20261225); C0=[k for k in C if B.cells[k][0]==0]; C1=[k for k in C if B.cells[k][0]==1]
pick=D+r.sample(C0,min(8,len(C0)))+r.sample(C1,min(8,len(C1)))
g={}                                    # identical answers to one question are shown once
for k in pick: g.setdefault((k[1],B.recs[k]["answer_text"].strip()),[]).append(k)
byq={}
for (q,a),ks in g.items(): byq.setdefault(q,[]).append((a,ks))
qs=list(byq); r.shuffle(qs); items=[]; key={}
for q in qs:
    L=byq[q]; r.shuffle(L); v=B.qs[q]["meta"]["v2"]
    for a,ks in L:
        i=hashlib.sha1((q+a).encode()).hexdigest()[:10]; key[i]=[list(k) for k in ks]
        items.append({"id":i,"l":v["language"],"q":v["question"],"g":v["expected_answer"],"r":[x["proposition"] for x in v["requirements"] if x.get("required",True)],"e":[(e.get("doc_title") or "",e["quote"]) for e in v["evidence"]],"a":a})
json.dump(key,open("rescore/key.json","w"),indent=0)
T='''<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Rescore old answers</title><style>
body{font:17px/1.65 Tahoma,Segoe UI,sans-serif;margin:0;background:#f4f4f1;color:#1c1c1c}main{max-width:860px;margin:auto;padding:18px 16px 120px}.c{background:#fff;border:1px solid #ddd;border-radius:10px;padding:14px 18px;margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere}
.c b{display:block;font-size:13px;color:#666;direction:ltr;text-align:left}.g{border-left:5px solid #2e7d4f}.a{border-left:5px solid #2b5fa8}[dir=rtl].g,[dir=rtl].a{border-left:1px solid #ddd;border-right:5px solid}nav{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid #ccc;padding:10px;text-align:center}
button{font:inherit;padding:8px 16px;margin:3px;border-radius:8px;border:1px solid #999;background:#fff;cursor:pointer}button.on{background:#1c1c1c;color:#fff}ul{margin:4px 0}details{margin:8px 0}</style><main><p id=p></p><div id=x></div></main><nav><button id=k1 onclick="s('right')">1 Right</button><button id=k2 onclick="s('partly')">2 Partly</button><button id=k3 onclick="s('wrong')">3 Wrong</button><button id=k4 onclick="s('unsure')">4 Not sure</button> &nbsp; <button onclick="go(-1)">Back</button><button onclick="go(1)">Next</button><button onclick="save()">Save file</button></nav><script>
const D=__D__,K='anyrag_rescore_v1';let R=JSON.parse(localStorage.getItem(K)||'{}'),i=Math.max(0,D.findIndex(d=>!R[d.id]));
const E=t=>String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function draw(){const d=D[i],r=d.l=='fa'?'rtl':'ltr';p.innerHTML='<b>'+(i+1)+' of '+D.length+'</b> · scored '+Object.keys(R).length+'<br><small>Right = gives every point of the correct answer and nothing false. Partly = something is missing, but nothing is false. Wrong = a false value or claim, or the main point is missing. Extra true detail is fine.</small>';
x.innerHTML=`<div class=c dir=${r}><b>Question</b>${E(d.q)}</div><div class="c g" dir=${r}><b>Correct answer</b>${E(d.g)}</div><div class="c a" dir=${r}><b>Answer to score</b>${E(d.a)}</div><details><summary>Points needed and source text</summary><div class=c dir=${r}><ul>${d.r.map(t=>'<li>'+E(t)+'</li>').join('')}</ul>${d.e.map(e=>'<p><small>'+E(e[0])+'</small><br>'+E(e[1])+'</p>').join('')}</div></details>`;
['right','partly','wrong','unsure'].forEach((v,j)=>document.getElementById('k'+(j+1)).className=R[d.id]==v?'on':'');scrollTo(0,0)}
function s(v){R[D[i].id]=v;localStorage.setItem(K,JSON.stringify(R));if(i<D.length-1)i++;else if(Object.keys(R).length==D.length)save();draw()}function go(n){i=Math.min(D.length-1,Math.max(0,i+n));draw()}
function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({page:K,scores:R})],{type:'application/json'}));a.download='rescore_results.json';a.click()}
onkeydown=e=>{if('1234'.includes(e.key))s(['right','partly','wrong','unsure'][e.key-1]);if(e.key=='ArrowRight')go(1);if(e.key=='ArrowLeft')go(-1)};draw()</script>'''
open("rescore/rescore.html","w",encoding="utf-8").write(T.replace("__D__",json.dumps(items,ensure_ascii=False).replace("</","<\\/")))
print("disputed cells",len(D),"controls",len(pick)-len(D),"answers on page",len(items),"questions",len(qs),"chars",sum(len(x["a"]) for x in items))

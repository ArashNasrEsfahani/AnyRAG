"""Descriptive results promised in the plan beside analyze_v3.py; no tests here.  extra_v3.py QUESTIONS RUNROOT FINAL.jsonl OUT.json
Complete evidence per system and language, packs completed and kept against Hybrid, fallbacks, tokens and time, genre, invalid agent turns."""
import collections, glob, json, statistics as st, sys
from pathlib import Path
H = Path(__file__).resolve().parent; WORK = H.parent; sys.path.insert(0, str(WORK/"swap_v3")); import swap as W; from locate import locate
qf, root, fin, outf = sys.argv[1:]; rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
Q = {q["id"]: q["meta"]["v2"] for q in rd(qf)}; DOC = {}; S = {r["rid"]: r["strict"] for r in rd(fin)} if Path(fin).exists() else {}
def doc(i):
    if i not in DOC: j = json.loads((WORK/"corpus/docs"/(i.replace("/", "_")+".json")).read_text(encoding="utf-8")); DOC[i] = (j["text"], sorted(tuple(u["span"]) for u in j["units"]), j["title"])
    return DOC[i]
EV = {}
def ev(q):
    if q not in EV:
        o = []
        for e in Q[q]["evidence"]:
            t, u, title = doc(e["doc_id"]); z = locate(e["quote"], t, e.get("start"))
            o.append({"id": e["id"], "title": e.get("doc_title") or title, "quote": t[z[0]:z[1]] if z else e["quote"], "passage": W.widen(t, u, *z) if z else e["quote"]})
        EV[q] = o
    return EV[q]
C = collections.defaultdict(dict); chars = collections.defaultdict(list); lat = collections.defaultdict(list); F = collections.defaultdict(collections.Counter); AG = collections.defaultdict(collections.Counter); acc = collections.defaultdict(lambda: collections.defaultdict(list)); unread = collections.Counter()
for d in ("glm", "sonnet"):
    for f in sorted(glob.glob("%s/%s/*_*.jsonl" % (root, d))):
        if "ledger" in f: continue
        for r in rd(f):
            q = r["question_id"]
            if r["error"] or q not in Q: continue
            k = r["approach"]+("" if d == "glm" else " Claude"); v = Q[q]; chars[k].append(r["evidence_chars"]); lat[k].append(r["latency_ms"]/1000)
            for z in ("setr", "lex5b"):
                s = (r["trace"].get(z) or {}).get("selector")
                if s: F[k]["calls"] += 1; F[k]["fell back"] += bool(s.get("fallback")); F[k]["reason: "+str(s.get("reason"))[:40]] += bool(s.get("fallback"))
            if r["approach"] == "AGENT": AG[k]["answers"] += 1; AG[k]["searches"] += r["trace"]["tool_calls"].get("search", 0); AG[k]["invalid turns"] += r["trace"].get("invalid_turns", 0); AG[k]["source "+str(r["trace"].get("evidence_source"))] += 1
            if not v["answerable"]: continue
            if S.get(r["meta"]["identity"]["rid"]) is not None: acc[k][v.get("genre") or r["pool_id"]].append(S[r["meta"]["identity"]["rid"]])
            try: b, _ = W.split_user(r["answer_messages"][1]["content"]); ok = W.complete(W.present(W.parse(b), ev(q)), v["evidence_bundles"])
            except Exception as e: unread[k+" "+type(e).__name__] += 1; continue
            C[k].setdefault((q, r["replicate"]), bool(ok))
out = {"complete_evidence": {}, "against_hybrid": {}, "fallbacks": {k: dict(+v) for k, v in F.items()}, "agent": {k: dict(v) for k, v in AG.items()}, "evidence_chars_mean": {k: round(st.mean(v)) for k, v in chars.items()}, "seconds_median": {k: round(st.median(v), 1) for k, v in lat.items()}, "by_genre": {k: {g: [round(100*st.mean(x), 1), len(x)] for g, x in sorted(v.items())} for k, v in acc.items()}, "unread_packs": dict(unread)}
for k, d in C.items():
    out["complete_evidence"][k] = {l: "%d/%d" % (sum(o for (q, _), o in d.items() if Q[q]["language"] == l), sum(Q[q]["language"] == l for q, _ in d)) for l in ("fa", "en")}
    if k != "HYBRID":
        h = {q: o for (q, n), o in C["HYBRID"].items() if n == 0}; out["against_hybrid"][k] = {l: dict(zip(("incomplete", "completed", "complete", "kept"), (len(a), sum(a), len(b), sum(b)))) for l in ("fa", "en") for a, b in [([o for (q, n), o in d.items() if n == 0 and h.get(q) is False and Q[q]["language"] == l], [o for (q, n), o in d.items() if n == 0 and h.get(q) and Q[q]["language"] == l])]}
T = collections.defaultdict(lambda: [0, 0, 0.0, set()])
for f in glob.glob("%s/glm/ledger*.jsonl" % root):
    for r in rd(f):
        a = str(r.get("approach")); a = {"HYBRID_AGENT": "AGENT"}.get(a, a)
        if r["kind"] != "chat" or r.get("question_id") not in Q: continue
        t = T[a]; t[0] += r.get("prompt_tokens") or 0; t[1] += r.get("completion_tokens") or 0; t[2] += r.get("cost_usd") or 0; t[3].add((r["question_id"], r.get("replicate"), Path(f).name if a == "AGENT" else ""))
out["ledger_totals_glm"] = {a: {"in": t[0], "out": t[1], "usd": round(t[2], 4)} for a, t in T.items()}
Path(outf).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(out, ensure_ascii=False, indent=None)[:3500])

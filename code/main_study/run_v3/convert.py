"""Frozen v3 questions -> the runner/judge file format of the old test. Text is copied unchanged; nothing is sent anywhere."""
import collections, hashlib, json, re
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent; src = W/"testset_v3/final_v2/questions.jsonl"
raw = src.read_bytes(); sha = hashlib.sha256(raw).hexdigest(); assert sha == (src.parent/"SHA256.txt").read_text().split()[0]
CORP = {"RPT-fa": "C", "RPT-en": "D", "BOOK-fa": "K", "BOOK-en": "K", "LAW-fa": "L", "LAW-en": "L"}
FMT = {"single": "v2_single", "list": "v2_list", "comparison": "v2_comparison", "series": "v2_series", "explanation": "v2_explanation"}
P = {p: json.loads((W/f"multidoc/pools/{p}.json").read_text(encoding="utf-8")) for p in CORP}
EXC = set(json.loads((src.parent/"EXCLUDED.json").read_text())["ids"])
out = []
for l in raw.decode("utf-8").splitlines():
    q = json.loads(l)
    if q["id"] in EXC: continue
    p, L = q["pool_id"], q["language"]; ids = {d["doc_id"] for d in P[p]["docs"]}
    def did(d):
        x = "%s.%s.%s" % (CORP[p], re.sub(r"_%s$" % L, "", d.split("/")[1]), L); assert x in ids, (d, x); return x
    ab = q["tier"] == "AB"
    ev = [{"id": e["id"], "doc_id": did(e["doc"]), "doc_title": None, "role": "evidence", "quote": e["quote"], "supports": e["supports"]} for e in q["evidence"]]
    v2 = {"schema": "question-v2", "id": q["id"], "split": "test_v3", "tier": None if ab else q["tier"], "language": L, "domain": q["domain"], "pool_id": p, "question": q["question"],
          "expected_answer": q["expected_answer"], "answer_format": q["answer_format"], "answerable": not ab, "evidence": ev, "evidence_bundles": q["bundles"],
          "requirements": [{"id": r["id"], "proposition": r["text"], "subject": None, "aspect": {"label": "answer"}, "constraints": {}, "required": True, "kind": "fact"} for r in q["requirements"]],
          "absence_audit": {"missing_obligation": None, "neighbouring_facts": []}}
    # unanswerable questions: neutral format, so the prompt does not reveal that no answer exists
    fmt = "v2_single" if ab else FMT[q["answer_format"]]
    d = {"id": q["id"], "corpus": CORP[p], "question_fa": "", "question_en": "", "answer_fa": "", "answer_en": "", "answer_type": "unanswerable" if ab else "multi", "gold_units": {},
         "doc_scope": "corpus", "type": "unanswerable" if ab else "multidoc", "schema": "question-v2-run", "answer_format": fmt, "pool_id": p,
         "meta": {"experiment": "multidoc", "experiment_id": "testset-v3", "lang": L, "setting": f"{L}-{L}", "tier": v2["tier"], "domain": q["domain"], "schema_answer_format": q["answer_format"], "v2_source": {"file_sha256": sha}, "v2": v2},
         "accepted_evidence_sets": [], "source_block": q["source_group"]}
    d["question_"+L], d["answer_"+L] = q["question"], q["expected_answer"]
    for b in q["bundles"]:
        s = sorted({e["doc_id"] for e in ev if e["id"] in b})
        if s not in d["accepted_evidence_sets"]: d["accepted_evidence_sets"].append(s)
    out.append(d)
(H/"questions").mkdir(exist_ok=True)
for p in CORP: (H/f"questions/v3_{p}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in out if x["pool_id"] == p), encoding="utf-8", newline="\n")
(H/"questions/v3_all.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in out), encoding="utf-8", newline="\n")
print(len(out), sha[:12], collections.Counter(x["answer_format"] for x in out))

"""Checks work/testset_v3/candidates/RPT-en.jsonl. Prints counts and ids only, never question text."""
import json, os, sys
from collections import Counter
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PATH = os.path.join(ROOT, "work", "testset_v3", "candidates", "RPT-en.jsonl")
KEYS = ["id","pool_id","language","domain","tier","traps","question","question_gloss_en","expected_answer",
        "expected_answer_gloss_en","answer_format","requirements","evidence","bundles","tier_reason","why_interesting","source_group"]
TRAPS = {"near_duplicate","version_change","exception","definition_bridge","entity_bridge","paraphrase_gap","exact_token",
         "table_context","unit_scale","buried_detail","scattered_list","restated_or_restricted","false_premise_near_miss"}
FORMATS = {"single","list","comparison","series","explanation","abstain"}
TARGET = {"T1": 10, "T2": 24, "T3": 24, "AB": 5}
errs, recs, docs = [], [], {}
def doc(d):
    if d not in docs:
        with open(os.path.join(ROOT, "corpus", "extracted", *d.split("/"), "document.md"), encoding="utf-8", newline="") as f:
            docs[d] = f.read()
    return docs[d]
with open(PATH, encoding="utf-8") as f:
    for n, line in enumerate(f, 1):
        try: recs.append(json.loads(line))
        except ValueError as e: errs.append(f"line {n}: invalid JSON {e}")
ids = Counter(r["id"] for r in recs)
errs += [f"duplicate id {i}" for i, c in ids.items() if c > 1]
if len({r["question"] for r in recs}) != len(recs): errs.append("duplicate question")
main, used = Counter(), Counter()
for r in recs:
    i, t = r["id"], r["tier"]
    if list(r) != KEYS: errs.append(f"{i}: keys differ")
    if not i.startswith(f"V3-RPT-en-{t}-"): errs.append(f"{i}: id/tier mismatch")
    if set(r["traps"]) - TRAPS: errs.append(f"{i}: unknown trap")
    if not 1 <= len(r["traps"]) <= 3: errs.append(f"{i}: trap count")
    if ("false_premise_near_miss" in r["traps"]) != (t == "AB"): errs.append(f"{i}: AB trap misuse")
    if r["answer_format"] not in FORMATS: errs.append(f"{i}: answer_format")
    ev = {e["id"]: e for e in r["evidence"]}; rq = {q["id"] for q in r["requirements"]}
    if t == "AB":
        if ev or rq or r["bundles"]: errs.append(f"{i}: AB must be empty")
        if not r["tier_reason"]: errs.append(f"{i}: AB search missing")
        continue
    if not ev or not rq or not r["bundles"]: errs.append(f"{i}: missing evidence/requirements/bundles")
    for e in ev.values():
        if len(e["quote"]) < 8 or e["quote"] not in doc(e["doc"]): errs.append(f"{i} {e['id']}: quote not in document")
        if set(e["supports"]) - rq: errs.append(f"{i} {e['id']}: unknown requirement")
    for b in r["bundles"]:
        if set(b) - set(ev): errs.append(f"{i}: bundle names unknown evidence"); continue
        if set().union(*[ev[x]["supports"] for x in b]) != rq: errs.append(f"{i}: bundle does not cover all requirements")
        nd = len({ev[x]["doc"] for x in b})
        if t == "T3" and nd < 2: errs.append(f"{i}: T3 bundle has one document")
        if t in ("T1", "T2") and nd != 1: errs.append(f"{i}: T1/T2 bundle spans documents")
        if t == "T2" and len(b) < 2: errs.append(f"{i}: T2 bundle has one span")
    main[r["evidence"][0]["doc"]] += 1
    used.update({e["doc"] for e in ev.values()})
for d, c in main.items():
    if c > 6: errs.append(f"{d}: main document of {c} questions")
tiers = Counter(r["tier"] for r in recs)
for t, c in TARGET.items():
    if tiers[t] != c: errs.append(f"tier {t}: {tiers[t]} of {c}")
base = os.path.join(ROOT, "corpus", "extracted")
print("tiers", dict(tiers), "total", len(recs))
print("traps", dict(Counter(x for r in recs for x in r["traps"]).most_common()))
print("formats", dict(Counter(r["answer_format"] for r in recs)))
print("T3 with three documents", [r["id"] for r in recs if r["tier"] == "T3" and len({e["doc"] for e in r["evidence"]}) > 2])
print("documents used", len(used))
for d in sorted(used): print(f"  {d}: used in {used[d]}, main in {main[d]}")
print("ERRORS" if errs else "NO ERRORS"); print("\n".join(errs))
sys.exit(bool(errs))

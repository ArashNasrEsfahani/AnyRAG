"""Checks work/testset_v3/candidates/BOOK-fa.jsonl. Prints ids and counts only, no question text."""
import json, os, re, sys
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
F = os.path.join(ROOT, "work", "testset_v3", "candidates", "BOOK-fa.jsonl")
CORPUS = os.path.join(ROOT, "corpus", "extracted")
TRAPS = set("near_duplicate version_change exception definition_bridge entity_bridge paraphrase_gap exact_token table_context unit_scale buried_detail scattered_list restated_or_restricted false_premise_near_miss".split())
FIELDS = "id pool_id language domain tier traps question question_gloss_en expected_answer expected_answer_gloss_en answer_format requirements evidence bundles tier_reason why_interesting source_group".split()
FORMATS = {"single", "list", "comparison", "series", "explanation", "abstain"}
err, recs, docs = [], [], {}
for n, line in enumerate(open(F, encoding="utf-8"), 1):
    try: recs.append(json.loads(line))
    except ValueError as e: err.append(f"line {n}: bad JSON {e}")
def text(d):
    if d not in docs: docs[d] = open(os.path.join(CORPUS, d, "document.md"), encoding="utf-8").read()
    return docs[d]
for d, c in Counter(r["id"] for r in recs).items():
    if c > 1: err.append(f"{d}: duplicate id")
for q, c in Counter(r["question"] for r in recs).items():
    if c > 1: err.append("duplicate question text")
for r in recs:
    i = r["id"]; bad = lambda m: err.append(f"{i}: {m}")
    if list(r) != FIELDS: bad("fields")
    if not re.fullmatch(r"V3-BOOK-fa-(T1|T2|T3|AB)-\d{3}", i) or i.split("-")[3] != r["tier"]: bad("id")
    if r["answer_format"] not in FORMATS: bad("format")
    if not 1 <= len(r["traps"]) <= 3 or not set(r["traps"]) <= TRAPS: bad("traps")
    if ("false_premise_near_miss" in r["traps"]) != (r["tier"] == "AB"): bad("AB trap")
    if re.search("[يكى]", r["question"] + r["expected_answer"]): bad("Arabic letter forms")
    if re.search(r"\bمی \S|\bنمی \S| ها\b| های\b", r["question"] + " " + r["expected_answer"]): bad("missing half-space")
    if any(not r[k] for k in FIELDS if k not in ("requirements", "evidence", "bundles")): bad("empty field")
    ev = {e["id"]: e for e in r["evidence"]}; req = {q["id"] for q in r["requirements"]}
    if r["tier"] == "AB":
        if ev or req or r["bundles"]: bad("AB must have no evidence")
        continue
    if not (ev and req and r["bundles"]): bad("empty evidence")
    if len(ev) != len(r["evidence"]): bad("duplicate evidence id")
    for e in ev.values():
        if not e["quote"] or e["quote"] not in text(e["doc"]): bad(f"{e['id']} not a substring")
        elif text(e["doc"]).count(e["quote"]) > 1: print("note:", i, e["id"], "quote occurs more than once")
        if not e["supports"] or not set(e["supports"]) <= req: bad(f"{e['id']} supports")
    for b in r["bundles"]:
        if not set(b) <= set(ev): bad("bundle reference"); continue
        if set().union(*(ev[x]["supports"] for x in b)) != req: bad(f"bundle {b} misses a requirement")
        nd = len({ev[x]["doc"] for x in b})
        if r["tier"] == "T3" and nd < 2: bad("T3 bundle uses one document")
        if r["tier"] in ("T1", "T2") and nd != 1: bad("T1/T2 bundle uses several documents")
        if r["tier"] == "T2" and len(b) < 2: bad("T2 bundle has one passage")
    if set().union(*map(set, r["bundles"])) != set(ev): bad("evidence outside every bundle")
tiers = Counter(r["tier"] for r in recs)
want = {"T1": 10, "T2": 24, "T3": 24, "AB": 5}
if dict(tiers) != want: err.append(f"tier counts {dict(tiers)}")
print("records", len(recs), dict(tiers))
print("traps", dict(Counter(t for r in recs for t in r["traps"]).most_common()))
print("traps under 3:", [t for t in TRAPS if sum(t in r["traps"] for r in recs) < 3])
print("formats", dict(Counter(r["answer_format"] for r in recs)))
print("records per document", dict(Counter(d.split("wikisource_")[1] for r in recs for d in {e["doc"] for e in r["evidence"]}).most_common()))
print("three-document bundles", [r["id"] for r in recs if r["bundles"] and min(len({e["doc"] for e in r["evidence"] if e["id"] in b}) for b in r["bundles"]) > 2])
print("errors", len(err)); [print(" ", e) for e in err]
sys.exit(bool(err))

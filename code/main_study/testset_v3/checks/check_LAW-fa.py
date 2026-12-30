"""Checks candidates/LAW-fa.jsonl. Prints counts and ids only, never question text."""
import collections, json, pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
FILE = ROOT / "work/testset_v3/candidates/LAW-fa.jsonl"
POOL = ROOT / "corpus/extracted"
WANT = {"T1": 10, "T2": 24, "T3": 24, "AB": 5}
TRAPS = {"near_duplicate", "version_change", "exception", "definition_bridge", "entity_bridge",
         "paraphrase_gap", "exact_token", "table_context", "unit_scale", "buried_detail",
         "scattered_list", "restated_or_restricted", "false_premise_near_miss"}
KEYS = {"id", "pool_id", "language", "domain", "tier", "traps", "question", "question_gloss_en",
        "expected_answer", "expected_answer_gloss_en", "answer_format", "requirements", "evidence",
        "bundles", "tier_reason", "why_interesting", "source_group"}
FORMATS = {"single", "list", "comparison", "series", "explanation", "abstain"}

errors, rows, texts = [], [], {}
for n, line in enumerate(FILE.read_text(encoding="utf-8").splitlines(), 1):
    try:
        rows.append(json.loads(line))
    except ValueError as e:
        errors.append(f"line {n}: bad JSON ({e})")


def text(doc):
    if doc not in texts:
        with open(POOL / doc / "document.md", encoding="utf-8", newline="") as f:
            texts[doc] = f.read()
    return texts[doc]


def bad(r, msg):
    errors.append(f"{r.get('id')}: {msg}")


ids = [r["id"] for r in rows]
if len(ids) != len(set(ids)):
    errors.append("duplicate ids")
if len({r["question"] for r in rows}) != len(rows):
    errors.append("duplicate questions")
for r in rows:
    if set(r) != KEYS:
        bad(r, f"keys differ: {set(r) ^ KEYS}")
    if not re.fullmatch(rf"V3-LAW-fa-{r['tier']}-\d{{3}}", r["id"]):
        bad(r, "id does not match tier")
    if not 1 <= len(r["traps"]) <= 3 or set(r["traps"]) - TRAPS:
        bad(r, "traps")
    if r["answer_format"] not in FORMATS:
        bad(r, "answer_format")
    if re.search("[يك]", r["question"] + r["expected_answer"]):
        bad(r, "Arabic yeh/kaf in Persian text")
    if r["tier"] == "AB":
        if r["requirements"] or r["evidence"] or r["bundles"] or r["answer_format"] != "abstain":
            bad(r, "AB must have no evidence")
        continue
    if "false_premise_near_miss" in r["traps"]:
        bad(r, "AB-only trap")
    ev = {e["id"]: e for e in r["evidence"]}
    req = {q["id"] for q in r["requirements"]}
    if len(ev) != len(r["evidence"]) or not req or not r["bundles"]:
        bad(r, "evidence ids, requirements or bundles")
    for e in ev.values():
        if not e["quote"].strip() or e["quote"] not in text(e["doc"]):
            bad(r, f"{e['id']} is not an exact substring")
        if not e["supports"] or set(e["supports"]) - req:
            bad(r, f"{e['id']} supports")
    if set(ev) - {i for b in r["bundles"] for i in b}:
        bad(r, "evidence unused by any bundle")
    for b in r["bundles"]:
        if set(b) - set(ev):
            bad(r, "bundle names unknown evidence")
            continue
        if {s for i in b for s in ev[i]["supports"]} != req:
            bad(r, f"bundle {b} does not cover all requirements")
        docs = {ev[i]["doc"] for i in b}
        if r["tier"] == "T3" and len(docs) < 2 or r["tier"] in ("T1", "T2") and len(docs) != 1:
            bad(r, f"bundle {b} has {len(docs)} documents")
        if r["tier"] == "T2" and len(b) < 2:
            bad(r, f"T2 bundle {b} has one quote")

tiers = collections.Counter(r["tier"] for r in rows)
if tiers != WANT:
    errors.append(f"tier counts {dict(tiers)}")
main = collections.Counter(r["evidence"][0]["doc"] for r in rows if r["evidence"])
if len(main) != 13 or max(main.values()) > 6:
    errors.append("main-document spread")
print("rows", len(rows), dict(tiers))
print("traps", dict(collections.Counter(t for r in rows for t in r["traps"]).most_common()))
print("formats", dict(collections.Counter(r["answer_format"] for r in rows)))
used = collections.Counter(d for r in rows for d in {e["doc"] for e in r["evidence"]})
for d in sorted(used):
    print(f"{d:62} main {main[d]:2}  used {used[d]:2}")
print("\n".join(errors) if errors else "OK")
sys.exit(bool(errors))

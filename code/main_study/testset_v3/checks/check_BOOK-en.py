"""Checks candidates/BOOK-en.jsonl: JSON, ids, exact quotes, bundles, counts, traps."""
import json, collections, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
F = ROOT / "work/testset_v3/candidates/BOOK-en.jsonl"
KEYS = {"id","pool_id","language","domain","tier","traps","question","question_gloss_en","expected_answer","expected_answer_gloss_en","answer_format","requirements","evidence","bundles","tier_reason","why_interesting","source_group"}
TRAPS = {"near_duplicate","version_change","exception","definition_bridge","entity_bridge","paraphrase_gap","exact_token","table_context","unit_scale","buried_detail","scattered_list","restated_or_restricted","false_premise_near_miss"}
bad, docs, ids = [], {}, set()
tiers, traps, used = collections.Counter(), collections.Counter(), collections.Counter()
for n, line in enumerate(F.open(encoding="utf-8"), 1):
    r = json.loads(line); i = r["id"]
    def ck(ok, msg):
        if not ok: bad.append(f"{i}: {msg}")
    ck(set(r) == KEYS, "keys"); ck(i not in ids, "duplicate id"); ids.add(i)
    ck(i.split("-")[3] == r["tier"], "id/tier"); tiers[r["tier"]] += 1
    ck(1 <= len(r["traps"]) <= 3 and set(r["traps"]) <= TRAPS, "traps"); traps.update(r["traps"])
    ck(r["answer_format"] in {"single","list","comparison","series","explanation","abstain"}, "format")
    rq = {x["id"] for x in r["requirements"]}; ev = {e["id"]: e for e in r["evidence"]}
    ck(len(ev) == len(r["evidence"]), "evidence ids")
    for e in r["evidence"]:
        d = e["doc"]
        if d not in docs:
            docs[d] = (ROOT / "corpus/extracted" / d / "document.md").open(encoding="utf-8", newline="").read()
        ck(e["quote"].strip() and e["quote"] in docs[d], e["id"] + " quote not exact")
        ck(e["supports"] and set(e["supports"]) <= rq, e["id"] + " supports")
    for b in r["bundles"]:
        ck(set(b) <= set(ev), "bundle reference")
        ck({s for x in b if x in ev for s in ev[x]["supports"]} == rq, "bundle does not cover requirements")
        nd = len({ev[x]["doc"] for x in b if x in ev})
        if r["tier"] == "T3": ck(nd >= 2, "T3 bundle with one document")
        else: ck(nd == 1, "T1/T2 bundle must use one document")
        if r["tier"] == "T2": ck(len(b) >= 2, "T2 bundle with one quote")
    ck(set(ev) == {x for b in r["bundles"] for x in b}, "evidence outside bundles")
    if r["tier"] == "AB": ck(not rq and not ev and not r["bundles"] and "false_premise_near_miss" in r["traps"], "AB fields")
    else: ck(rq and ev and r["bundles"], "empty fields")
    used.update({e["doc"].split("/")[1] for e in r["evidence"]})
want = {"T1": 10, "T2": 24, "T3": 24, "AB": 5}
if dict(tiers) != want: bad.append(f"counts {dict(tiers)} != {want}")
bad += [f"trap {t} used {c} times" for t, c in traps.items() if c < 3]
print("records", len(ids), dict(tiers)); print("traps", dict(traps.most_common()))
print("questions citing each document:"); [print("  ", c, d) for d, c in used.most_common()]
print("PROBLEMS" if bad else "ALL CHECKS PASSED", *bad, sep="\n"); sys.exit(bool(bad))

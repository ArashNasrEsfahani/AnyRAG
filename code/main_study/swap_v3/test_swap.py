"""Offline tests: py -3 test_swap.py   (no API). Part 1 synthetic; part 2 rebuilds saved packs of the OLD test."""
import json, sys
from collections import Counter
from pathlib import Path
import swap as W

WORK = Path(__file__).resolve().parents[1]


def synth():
    fill = lambda k, n=600: ("Doc %s > s" % k, (("filler %s text number word " % k) * 60)[:n])
    E1 = {"id": "E1", "title": "Doc A", "quote": "The fee agreed by operator Alpha was 123 million euros in total."}
    E2 = {"id": "E2", "title": "Doc B", "quote": "Operator Beta agreed to pay 456 million euros for the extension."}
    ev, bun = [E1, E2], [["E1", "E2"]]
    ranked = [fill("r%d" % i, 900) for i in range(8)]
    a = ("Doc A > s", "Intro. " + E1["quote"] + " More words here." * 20)
    b = ("Doc B > s", E2["quote"] + " Other words here." * 20)
    q, ans = "What did each pay?", "123 and 456 million euros"
    # round trip
    its = [a, fill("x"), b, fill("y"), fill("z")]
    assert W.parse(W.render(its)) == its
    # REMOVE
    k, r, why = W.build(its, ev, bun, ranked, q, ans)
    assert k == "REMOVE" and r, why
    assert not W.complete(W.present(r["REMOVE"], ev), bun) and W.complete(W.present(r["REMOVE_SHAM"], ev), bun)
    assert sum(x != y for x, y in zip(its, r["REMOVE"])) == 1 == sum(x != y for x, y in zip(its, r["REMOVE_SHAM"]))
    # ADD: inserted text and control sit at the same place, everything else equal
    its = [a, fill("x"), fill("y"), fill("z")]
    k, r, why = W.build(its, ev, bun, ranked, q, ans)
    assert k == "ADD" and r, why
    A, S = r["ADD"], r["ADD_SHAM"]
    assert len(A) == len(S) and [i for i in range(len(A)) if A[i] != S[i]] == [r["info"]["at"]]
    assert W.complete(W.present(A, ev), bun) and W.present(S, ev) == {"E1"}
    # the quote under a wrong document does not count
    assert W.present([("Doc C > s", E1["quote"])], ev) == set()
    # alternative bundles: both must be broken
    k, r, why = W.build([a, fill("x"), b, fill("y"), fill("z")], ev, [["E1"], ["E2"]], ranked, q, ans)
    assert r and W.present(r["REMOVE"], ev) == set() and len(r["info"]["swapped"]) == 2, why
    # filler that holds an answer number, evidence or duplicate text is refused
    bad = [("Doc Q", "It was 456 again. " * 30), ("Doc A > t", E1["quote"] * 5), fill("x")]
    assert W.usable_filler(bad, its, ev, q, ans) == []
    # exclusions are reported with a reason
    assert W.build([a, b], ev, bun, ranked, q, ans)[2] == "no non-evidence items for the control"
    assert W.build([a, fill("x"), fill("y")], ev, bun, [], q, ans)[2] == "not enough filler"
    # widen
    x = "Table of fees\n\n7\n\nend"
    assert W.widen(x, [(0, 13), (15, 16), (18, 21)], 15, 16, low=10) == "Table of fees\n\n7"
    y = "word " * 1000
    p = W.widen(y, [(0, len(y))], 2500, 2509); assert len(p) <= W.MAX_PASSAGE and y[2500:2509].strip() in p
    # analysis: clear effect, no effect
    assert W.effect([(i, i, 1, i % 4 == 0) for i in range(60)])["p"] < .001
    z = W.effect([(i, i, i % 2, (i + 1) % 2) for i in range(60)]); assert z["p"] > .5 and abs(z["effect_pp"]) < 1e-9
    print("synthetic tests passed")


DOCS = {}


def passage(e):
    d = DOCS.get(e["doc_id"])
    if d is None:
        j = json.loads((WORK / "corpus/docs" / (e["doc_id"].replace("/", "_") + ".json")).read_text(encoding="utf-8"))
        d = DOCS[e["doc_id"]] = (j["text"], sorted(tuple(u["span"]) for u in j["units"]))
    assert d[0][e["start"]:e["end"]] == e["quote"], e["doc_id"]
    p = W.widen(d[0], d[1], e["start"], e["end"])
    assert W.coverage(e["quote"], W.norm(p)) >= W.PRESENT
    return p


def real():
    PH = WORK / "posthoc_2026-11" / "S2a_packs" / "packs"
    TR = WORK / "datasets_v2" / "test_run" / "packs"
    qs = [json.loads(l) for l in open(WORK / "datasets_v2/test_freeze/questions/test_v2judge_all.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["meta"]["v2"]["answerable"]]
    reach = {(c["arm"], c["q"]): c["reach"] for c in
             json.loads((WORK / "posthoc_2026-11/S7_analysis/reach.json").read_text(encoding="utf-8"))["per_cell"]}
    out = {}
    for arm, d, wide in (("HYBRID_6000", "HYBRID", "HYBRID_24000"), ("HR_6000", "HYBRID_rerank-0c0612fe", "HR_24000")):
        n, why, agree, same = Counter(), Counter(), 0, 0
        for q in qs:
            v = q["meta"]["v2"]
            user = json.loads((TR / d / ("%s__%s.json" % (q["id"], q["meta"]["setting"]))).read_text(encoding="utf-8"))["messages"][1]["content"]
            block, tail = W.split_user(user)
            items = W.parse(block)
            same += W.join_user(items, tail) == user
            w = W.parse(W.split_user(json.loads((PH / wide / (q["id"] + ".json")).read_text(encoding="utf-8"))["messages"][1]["content"])[0])
            ev = [{"id": e["id"], "title": e["doc_title"], "quote": e["quote"], "passage": passage(e)} for e in v["evidence"]]
            kind, r, y = W.build(items, ev, v["evidence_bundles"], w[len(items):], v["question"], v["expected_answer"])
            agree += (kind == "REMOVE") == (reach[(arm, q["id"])] == "complete")
            n[kind] += 1
            if r:
                n[kind + "_built"] += 1
            else:
                why[kind + ": " + y] += 1
        assert agree == 90, agree
        out[arm] = {"n": dict(n), "excluded": dict(why), "exact_round_trip": same}
        print(arm, json.dumps(out[arm]))
    return out


if __name__ == "__main__":
    synth()
    real()

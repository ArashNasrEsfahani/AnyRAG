"""Swap experiment: does the annotated evidence in a pack cause correct answers?

Pure text code: no API, no GPU, no file writes. A pack is a list of items (header, body), rendered as "[n] header\\nbody"
and joined by a blank line, exactly as ragbench.contracts.pack_evidence does.

Two paired comparisons, each with its own control. Within a pair everything except the swapped text is identical.
  ADD    (pack without a complete bundle): lowest-ranked non-evidence items give way to the missing passages.
  ADD_SHAM : the same items give way, at the same place, to unrelated text of the same length.
  REMOVE (pack with a complete bundle): the fewest items that break every bundle give way to unrelated text.
  REMOVE_SHAM : the same number of non-evidence items (nearest in length) give way to unrelated text.
Unrelated text ("filler") is the text the same retriever ranked next, so it is on topic but holds no annotated evidence.
Every built pack is checked again; a question that cannot be swapped fairly is returned with a reason, never dropped silently.
"""
import importlib.util
import itertools
import random
import re
from pathlib import Path

_p = Path(__file__).resolve().parents[2] / "ragbench" / "normalize.py"
_s = importlib.util.spec_from_file_location("_anyrag_normalize", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
norm = _m.normalize

PRESENT = 0.9        # quote counts as present (same rule as posthoc_2026-11/S7_analysis)
MIN_SEG = 12         # shortest verbatim segment that counts (same rule)
TOUCH = 40           # an item holding this many consecutive characters of a quote (or all of it) bears evidence
MIN_ITEM = 200       # shortest useful filler item, in characters
LEN_TOL = 0.05       # a swapped pack and its control may differ by at most 5% of the original length
MAX_REMOVE = 0.5     # at most half of the pack's items may be swapped
MIN_PASSAGE = 200    # an inserted passage shorter than this also takes the neighbouring text blocks
MAX_PASSAGE = 1000   # and it is never longer than this unless the quote is (retrieved chunks are up to 1000)
HDR = re.compile(r"^\[(\d+)\] (.*)$")


class Unfair(Exception):
    """The swap cannot be built under the rules; str(e) is the exclusion reason."""


# ---------------------------------------------------------------- packs
def parse(evidence):
    items, want = [], 1
    for line in evidence.split("\n"):
        m = HDR.match(line)
        if m and int(m.group(1)) == want:
            items.append((m.group(2), []))
            want += 1
        elif items:
            items[-1][1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in items]


def render(items):
    return "\n\n".join("[%d] %s\n%s" % (i, h, b) for i, (h, b) in enumerate(items, 1))


def split_user(user):
    """-> (evidence, tail) of the reader's user message; tail starts at the question."""
    if not user.startswith("Evidence:\n"):
        raise ValueError("not an evidence message")
    i = user.rfind("\n\nQuestion: ")
    return user[len("Evidence:\n"):i], user[i:]


def join_user(items, tail):
    return "Evidence:\n" + render(items) + tail


def size(items):
    return len(render(items))


# ---------------------------------------------------------------- evidence
def coverage(quote, hay):
    """Share of the normalised quote found verbatim in hay, in segments of at least MIN_SEG characters."""
    q = norm(quote)
    if not q:
        return 0.0
    if q in hay:
        return 1.0
    if len(q) <= MIN_SEG:
        return 0.0
    i = cov = 0
    while i < len(q):
        lo, hi = 0, len(q) - i
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if q[i:i + mid] in hay:
                lo = mid
            else:
                hi = mid - 1
        if lo >= MIN_SEG:
            cov += lo
            i += lo
        else:
            i += 1
    return cov / len(q)


def same_doc(header, title):
    h, t = norm(header), norm(title)
    return h == t or h.startswith(t + " > ")


def reach(items, evidence):
    """{evidence id: coverage over all items of its own document}"""
    out = {}
    for e in evidence:
        hay = "\x00".join(norm(b) for h, b in items if same_doc(h, e["title"]))
        out[e["id"]] = coverage(e["quote"], hay) if hay else 0.0
    return out


def present(items, evidence):
    return {k for k, v in reach(items, evidence).items() if v >= PRESENT}


def complete(have, bundles):
    return any(set(b) <= have for b in bundles)


def touches(quote, hay):
    q = norm(quote)
    return q in hay or any(q[i:i + TOUCH] in hay for i in range(0, len(q) - TOUCH + 1))


def bearing(item, evidence):
    return any(same_doc(item[0], e["title"]) and touches(e["quote"], norm(item[1])) for e in evidence)


def widen(text, units, a, b, low=MIN_PASSAGE, limit=MAX_PASSAGE):
    """The passage to insert for the quote text[a:b]: its whole text block(s), so that a bare number keeps its label.
    units: sorted (start, end) of the document's blocks. Short passages also take the block before, then after, in turn.
    A passage above the limit is cut to whole lines around the quote. The quote itself is always inside."""
    hit = [i for i, (x, y) in enumerate(units) if x < b and y > a]
    if not hit:
        return text[a:b]
    i, j, back = hit[0], hit[-1], True
    s, e = min(a, units[i][0]), max(b, units[j][1])
    while e - s < low and (i > 0 or j < len(units) - 1):
        if (back and i > 0) or j == len(units) - 1:
            i -= 1
            s = min(s, units[i][0])
        else:
            j += 1
            e = max(e, units[j][1])
        back = not back
    if e - s > limit:
        half = max(0, (limit - (b - a)) // 2)
        lo, hi = max(s, a - half), min(e, b + half)
        if lo > s:                                   # start at a line or word boundary
            k = min((x for x in (text.find("\n", lo, a), text.find(" ", lo, a)) if x >= 0), default=a - 1)
            lo = k + 1
        if hi < e:
            k = max(text.rfind("\n", b, hi), text.rfind(" ", b, hi))
            hi = k if k >= 0 else b
        s, e = lo, hi
    return text[s:e].strip()


# ---------------------------------------------------------------- filler
def _nums(t):
    return {x for x in re.findall(r"\d+(?:[.,]\d+)*", norm(t)) if len(x) >= 2}


def usable_filler(ranked, items, evidence, question, answer):
    """Next-ranked items that hold no annotated evidence, no answer number and no text already in the pack."""
    key = _nums(answer) - _nums(question)
    seen = {norm(b) for _, b in items}
    out = []
    for h, b in ranked:
        n = norm(b)
        if len(b) < MIN_ITEM or n in seen or any(n in s or s in n for s in seen):
            continue
        # a quote shorter than TOUCH (often a bare number) only counts inside its own document
        if any(touches(e["quote"], n) and (len(norm(e["quote"])) >= TOUCH or same_doc(h, e["title"])) for e in evidence):
            continue
        if key & _nums(b):
            continue
        seen.add(n)
        out.append((h, b))
    return out


def _cut(body, room):
    return body if len(body) <= room else body[:room - 2].rstrip() + " …"


class Filler:
    def __init__(self, pool):
        self.pool = list(pool)

    def take(self, target, title_only=False):
        """One item whose rendered length is close to target; the first (best ranked) one long enough, else fail."""
        for i, (h, b) in enumerate(self.pool):
            if title_only:
                h = h.split(" > ")[0]
            room = target - len(h) - 1
            if room >= 20 and len(b) >= room * 0.95:
                self.pool.pop(i)
                return h, _cut(b, room)
        raise Unfair("not enough filler")


def _blk(it):
    return len(it[0]) + 1 + len(it[1])


def _check(orig, a, b):
    lim = LEN_TOL * size(orig)
    if abs(size(a) - size(b)) > lim:
        raise Unfair("lengths differ")
    if size(a) > size(orig) + lim or size(b) > size(orig) + lim:
        raise Unfair("pack grew")


# ---------------------------------------------------------------- the two swaps
def build_add(items, evidence, bundles, ranked, question, answer):
    have = present(items, evidence)
    if complete(have, bundles):
        raise ValueError("ADD needs an incomplete pack")
    ev = {e["id"]: e for e in evidence}
    # the bundle that needs the least new text; ties: annotation order
    bundle = min(bundles, key=lambda b: sum(len(ev[x].get("passage") or ev[x]["quote"]) for x in b if x not in have))
    new = []
    for x in bundle:
        if x in have:
            continue
        it = (ev[x]["title"], ev[x].get("passage") or ev[x]["quote"])
        if any(it[0] == h and it[1] in b for h, b in new):
            continue
        new = [n for n in new if not (n[0] == it[0] and n[1] in it[1])] + [it]
    need = sum(_blk(i) + 2 for i in new)
    drop, freed = [], 0
    for i in range(len(items) - 1, -1, -1):
        if freed >= need:
            break
        if not bearing(items[i], evidence):
            drop.append(i)
            freed += _blk(items[i]) + 2
    if freed < need:
        raise Unfair("no room without cutting evidence")
    keep = [it for i, it in enumerate(items) if i not in drop]
    at = min(drop) - sum(1 for d in drop if d < min(drop))
    # give back what was freed beyond the need: the best-ranked dropped item keeps its beginning
    spare = freed - need
    first = items[min(drop)]
    room = spare - len(first[0]) - 3
    if room >= MIN_ITEM:
        keep.insert(at, (first[0], _cut(first[1], room)))
        at += 1
    f = Filler(usable_filler(ranked, items, evidence, question, answer))
    sham_new = [f.take(_blk(i), title_only=True) for i in new]
    add = keep[:at] + new + keep[at:]
    sham = keep[:at] + sham_new + keep[at:]
    _check(items, add, sham)
    if not complete(present(add, evidence), bundles):
        raise Unfair("bundle still incomplete after ADD")
    if present(sham, evidence) != present(keep, evidence) or not have <= present(sham, evidence):
        raise Unfair("control changed the evidence")
    return {"ADD": add, "ADD_SHAM": sham, "info": {"inserted": len(new), "dropped": len(drop), "at": at,
                                                   "chars": need, "n_items": len(items)}}


def build_remove(items, evidence, bundles, ranked, question, answer):
    have = present(items, evidence)
    if not complete(have, bundles):
        raise ValueError("REMOVE needs a complete pack")
    ev_idx = [i for i, it in enumerate(items) if bearing(it, evidence)]
    hit = None
    for k in range(1, len(ev_idx) + 1):
        ok = [c for c in itertools.combinations(ev_idx, k)
              if not complete(present([it for i, it in enumerate(items) if i not in c], evidence), bundles)]
        if ok:
            hit = min(ok, key=lambda c: (sum(_blk(items[i]) for i in c), c))
            break
        if k >= 4:
            break
    if hit is None:
        raise Unfair("evidence repeated in too many items")
    if len(hit) > MAX_REMOVE * len(items):
        raise Unfair("too much of the pack would change")
    free = [i for i in range(len(items)) if i not in ev_idx]
    if len(free) < len(hit):
        raise Unfair("no non-evidence items for the control")
    ctl = []
    for i in hit:
        j = min((x for x in free if x not in ctl), key=lambda x: (abs(_blk(items[x]) - _blk(items[i])), abs(x - i)))
        ctl.append(j)
    pool = usable_filler(ranked, items, evidence, question, answer)

    def swap(idx):
        f, out = Filler(pool), list(items)
        for i in idx:
            out[i] = f.take(_blk(items[i]))
        return out
    rem, sham = swap(hit), swap(ctl)
    _check(items, rem, sham)
    if complete(present(rem, evidence), bundles):
        raise Unfair("a bundle survived REMOVE")
    if not have <= present(sham, evidence):
        raise Unfair("control changed the evidence")
    d = sum(abs(_blk(items[a]) - _blk(items[b])) for a, b in zip(hit, ctl))
    return {"REMOVE": rem, "REMOVE_SHAM": sham,
            "info": {"swapped": list(hit), "control": ctl, "length_gap": d, "n_items": len(items)}}


def build(items, evidence, bundles, ranked, question, answer):
    """-> (kind, dict of packs or None, reason or None)"""
    kind = "REMOVE" if complete(present(items, evidence), bundles) else "ADD"
    try:
        f = build_remove if kind == "REMOVE" else build_add
        return kind, f(items, evidence, bundles, ranked, question, answer), None
    except Unfair as e:
        return kind, None, str(e)


# ---------------------------------------------------------------- analysis
def effect(rows, n_perm=10000, n_boot=5000, seed=0):
    """rows: (question, cluster, mean score with evidence, mean score without). Mean paired difference in points,
    exact-style sign-flip p over clusters (two-sided, Monte Carlo) and a cluster bootstrap 95% interval."""
    by = {}
    for _, c, a, b in rows:
        by.setdefault(c, []).append(a - b)
    s = [(sum(v), len(v)) for v in by.values()]
    n = len(rows)
    obs = sum(x for x, _ in s)
    r = random.Random(seed)
    ext = sum(abs(sum(x if r.random() < .5 else -x for x, _ in s)) >= abs(obs) - 1e-12 for _ in range(n_perm))
    bs = []
    for _ in range(n_boot):
        d = r.choices(s, k=len(s))
        bs.append(sum(x for x, _ in d) / sum(m for _, m in d))
    bs.sort()
    return {"n": n, "clusters": len(s), "effect_pp": 100 * obs / n, "p": (ext + 1) / (n_perm + 1),
            "ci_pp": [100 * bs[int(.025 * n_boot)], 100 * bs[int(.975 * n_boot) - 1]]}

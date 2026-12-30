"""Finds an annotated quote in the document text. Exact match first (as before); then by letters and digits only, because the annotation and the
index store the same page with other Arabic/Persian letter forms, spaces, bullets, page marks and image tags. Returns (start, end) or None."""
import re, unicodedata
K = str.maketrans("يكىةۀأإآ", "یکیههااا"); _C = {}
def key(t):
    o, m = [], []
    for i, ch in enumerate(t):
        for c in unicodedata.normalize("NFKC", ch).translate(K).casefold():
            if c.isalnum(): o.append(str(unicodedata.digit(c, c))); m.append(i)
    return "".join(o), m
def locate(quote, text, start=None):
    if start is not None and text[start:start+len(quote)] == quote: return start, start+len(quote)
    s = text.find(quote)
    if s >= 0: return s, s+len(quote)
    h = hash(text)
    if h not in _C: _C[h] = key(text)
    k, m = _C[h]; clean = re.sub(r"<!--.*?-->|!\[[^\]]*\]\([^)]*\)", "\n", quote, flags=re.S); a = key(clean)[0]
    if not a: return None
    p = k.find(a)
    if p >= 0: return m[p], m[p+len(a)-1]+1
    B = [b for b in (key(x)[0] for x in re.split(r"\n+", clean)) if b]; big = max(B, key=len)      # paragraph by paragraph around the longest one
    if len(big) < 20 or k.count(big) != 1: return None
    c = k.find(big); lo, hi, got = c, c+len(big), len(big); reach = 2*len(a)+600; j = B.index(big)
    for i, b in enumerate(B):
        if i == j: continue
        w0, w1 = max(0, c-reach), min(len(k), c+len(big)+reach); q = k.rfind(b, w0, c) if i < j else k.find(b, c+len(big), w1)
        if q >= 0: lo, hi, got = min(lo, q), max(hi, q+len(b)), got+len(b)
    return (m[lo], m[hi-1]+1) if got >= .9*len(a) and hi-lo <= 1.5*len(a)+200 else None

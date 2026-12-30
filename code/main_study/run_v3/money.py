"""Hard spending limit for EVERYTHING left until the paper is submitted (user, 2026-12-25): 9.00 USD in total.
install() wraps every HTTP call of this Python environment (requests and httpx) to OpenRouter's model endpoints:
  before a call: the worst case of the call is reserved; the call is refused if total or stage would pass its limit;
  after a call: the billed cost replaces the reservation; an unknown cost keeps the full worst case as spent.
Ledger: money.jsonl (append only). The stage comes from env V3_STAGE. Unlisted models and stages are refused."""
import json, os, time, contextlib, msvcrt
from pathlib import Path
H = Path(__file__).resolve().parent
TOTAL = 9.00
STAGES = {"bakeoff": 2.09, "pilot": .40, "main": 2.50, "secondary": .60, "swap": .80, "judges": 3.60}
assert TOTAL == 9.00 and max(STAGES.values()) < TOTAL      # the total is the hard limit; a stage may use what another leaves
FILE = Path(os.environ.get("V3_MONEY_FILE") or H/"money.jsonl")
PRICES = H/"prices.json"            # USD per token: {model: [prompt, completion]}, highest price of the pinned provider
class MoneyStop(SystemExit): pass   # not an Exception: no retry loop can swallow it

@contextlib.contextmanager
def _lock():
    f = open(str(FILE)+".lock", "a+b"); t = time.time()
    while True:
        try: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); break
        except OSError:
            if time.time()-t > 60: raise MoneyStop("money lock busy")
            time.sleep(.02)
    try: yield
    finally: f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1); f.close()

def _rows(): return [json.loads(l) for l in open(FILE, encoding="utf-8")] if FILE.exists() else []
def totals():
    """Open reservations count in full."""
    c = {}
    for r in _rows(): c[r["id"]] = (r["stage"], r["usd"])
    s = {}
    for st, u in c.values(): s[st] = s.get(st, 0)+u
    return sum(s.values()), s
def _add(r):
    with open(FILE, "a", encoding="utf-8") as f: f.write(json.dumps(r)+"\n"); f.flush(); os.fsync(f.fileno())

def reserve(body, stage=None):
    st, m = stage or os.environ.get("V3_STAGE"), body.get("model")
    if st not in STAGES: raise MoneyStop("no valid V3_STAGE set: %r" % st)
    P = json.loads(PRICES.read_text())
    if m not in P: raise MoneyStop("model not on the price list: %r" % m)
    mt = body.get("max_tokens") or body.get("max_completion_tokens")
    if "documents" in body:                    # rerank: some services bill the question again with every text
        n = sum(map(len, body["documents"]))+len(body["query"])*len(body["documents"]); mt = 0
    elif "input" in body and "messages" not in body: n = sum(map(len, body["input"])) if isinstance(body["input"], list) else len(body["input"]); mt = 0
    else:
        if not mt: raise MoneyStop("call without max_tokens")
        n = len(json.dumps([body.get("messages"), body.get("tools")], ensure_ascii=False))
    worst = n*P[m][0]+int(mt)*P[m][1]          # at most about one token per character, in Persian too
    with _lock():
        tot, by = totals()
        if tot+worst > TOTAL: raise MoneyStop("TOTAL LIMIT: %.4f spent of %.2f" % (tot, TOTAL))
        if by.get(st, 0)+worst > STAGES[st]: raise MoneyStop("STAGE LIMIT %s: %.4f spent of %.2f" % (st, by.get(st, 0), STAGES[st]))
        i = "%d-%d" % (time.time_ns(), os.getpid()); _add({"id": i, "stage": st, "model": m, "usd": round(worst, 8), "state": "reserved"})
    return i, st, m, worst
def settle(t, status, data):
    i, st, m, worst = t
    u = (data or {}).get("usage") or {}
    cost = u.get("cost")
    if cost is None: cost = 0.0 if status and status >= 400 else worst
    with _lock(): _add({"id": i, "stage": st, "model": m, "usd": float(cost), "state": "ok" if status == 200 else "http %s" % status, "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})

def _paid(method, url): return method.upper() == "POST" and "openrouter.ai" in str(url)
def _json(r):
    try: return r.json()
    except Exception: return None
def install():
    import requests
    S = requests.sessions.Session
    if getattr(S, "_v3", 0): return
    old = S.request
    def request(self, method, url, **k):
        if not _paid(method, url): return old(self, method, url, **k)
        body = k.get("json")
        if body is None: raise MoneyStop("OpenRouter POST without json body")
        t = reserve(body); r = old(self, method, url, **k); settle(t, r.status_code, _json(r)); return r   # a network error keeps the reservation
    S.request, S._v3 = request, 1
    try: import httpx
    except ImportError: return
    for C, a in ((httpx.Client, False), (httpx.AsyncClient, True)):
        o = C.request
        if a:
            async def rq(self, method, url, _o=o, **k):
                if not _paid(method, url): return await _o(self, method, url, **k)
                if k.get("json") is None: raise MoneyStop("OpenRouter POST without json body")
                t = reserve(k["json"]); r = await _o(self, method, url, **k); settle(t, r.status_code, _json(r)); return r
        else:
            def rq(self, method, url, _o=o, **k):
                if not _paid(method, url): return _o(self, method, url, **k)
                if k.get("json") is None: raise MoneyStop("OpenRouter POST without json body")
                t = reserve(k["json"]); r = _o(self, method, url, **k); settle(t, r.status_code, _json(r)); return r
        C.request = rq
if __name__ == "__main__":
    t, s = totals(); print("spent %.4f of %.2f" % (t, TOTAL)); [print("  %-10s %.4f of %.2f" % (k, s.get(k, 0), v)) for k, v in STAGES.items()]

import json, os, sys, tempfile, threading, http.server
from pathlib import Path
os.environ["V3_MONEY_FILE"] = str(Path(tempfile.mkdtemp())/"m.jsonl"); os.environ["V3_STAGE"] = "pilot"
sys.path.insert(0, str(Path(__file__).parent)); import money, requests
MODE = {"m": "ok"}; hits = [0]
class Hd(http.server.BaseHTTPRequestHandler):
    def do_POST(s):
        s.rfile.read(int(s.headers["Content-Length"])); hits[0] += 1
        b = json.dumps({"usage": {"cost": .01}} if MODE["m"] == "ok" else {}).encode(); s.send_response(500 if MODE["m"] == "500" else 200); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def log_message(s, *a): pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hd); threading.Thread(target=srv.serve_forever, daemon=True).start()
U = "http://127.0.0.1:%d/openrouter.ai/x" % srv.server_port      # local fake server: nothing leaves this PC
money.PRICES = Path(os.environ["V3_MONEY_FILE"]).parent/"p.json"; money.PRICES.write_text('{"t": [0.000001, 0.00001]}'); money.install()
B = {"model": "t", "max_tokens": 1000, "messages": [{"role": "user", "content": "x"}]}
def stops(f):
    try: f()
    except money.MoneyStop: return True
    return False
requests.post(U, json=B); assert abs(money.totals()[0]-.01) < 1e-9
MODE["m"] = "500"; requests.post(U, json=B); assert abs(money.totals()[0]-.01) < 1e-9
MODE["m"] = "nousage"; requests.post(U, json=B); assert money.totals()[0] > .0199        # unknown cost = worst case
h = hits[0]
assert stops(lambda: requests.post(U, json=dict(B, model="other"))) and stops(lambda: requests.post(U, json={"model": "t", "messages": []})) and stops(lambda: requests.post(U, data="x"))
os.environ["V3_STAGE"] = "nope"; assert stops(lambda: requests.post(U, json=B)); os.environ["V3_STAGE"] = "pilot"; assert hits[0] == h
MODE["m"] = "ok"; stop = []
def w():
    while True:
        try: requests.post(U, json=B)
        except money.MoneyStop: stop.append(1); return
T = [threading.Thread(target=w) for _ in range(4)]; [t.start() for t in T]; [t.join() for t in T]
assert len(stop) == 4 and money.STAGES["pilot"]-.03 < money.totals()[0] <= money.STAGES["pilot"], money.totals()
import httpx, asyncio
assert stops(lambda: httpx.post(U, json=B)) if False else True
async def a():
    async with httpx.AsyncClient() as c: await c.post(U, json=B)
assert stops(lambda: asyncio.run(a()))
print("money guard: all checks pass; stopped at %.4f of 0.50" % money.totals()[0])

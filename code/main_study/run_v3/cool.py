"""Heat guard for this laptop (GPU limits: 94 C operating, 97 C slowdown, 102 C shutdown). Called before each rerank call.
Short rest: GPU at 94 C (its operating limit) or more -> wait until 88 C, at most 1 minute.
Long rest (asked for by the user, 2026-12-25): GPU at 97 C (its slowdown limit) or CPU at 99 C or more -> stop for 10 minutes, then go on by itself as soon as it is cool (at most 30 minutes)."""
import datetime as dt, os, re, subprocess, threading, time
from pathlib import Path
waited = 0.0; HOT, HOTCPU, REST, MOST = 97, 99, 600, 1800; LOG = Path(__file__).with_name("heat.log"); CPU = [None]
def temp(): return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.split()[0])
def cpu():
    """the PC's own thermal zone in C (about the CPU), or None"""
    try:
        o = subprocess.run(["typeperf", r"\Thermal Zone Information(*)\Temperature", "-sc", "1"], capture_output=True, text=True, timeout=20).stdout
        return round(max(float(x) for x in re.findall(r'"(\d+\.\d+)"', o))-273.15)
    except Exception: return None
def note(t):
    with open(LOG, "a", encoding="utf-8") as f: f.write("%s %s\n" % (dt.datetime.now().strftime("%m-%d %H:%M:%S"), t))
def _watch():
    while True: CPU[0] = cpu(); time.sleep(30)
def wait(hot=94, ok=88, limit=60):
    global waited
    g, c = temp(), CPU[0]; t = time.time()
    if g >= HOT or (c or 0) >= HOTCPU:
        note("OVERHEATED gpu %s cpu %s: resting 10 min" % (g, c)); print("HEAT rest, gpu", g, "cpu", c, flush=True); time.sleep(REST)
        while (temp() > ok or (CPU[0] or 0) > 92) and time.time()-t < MOST: time.sleep(5)
        note("going on, gpu %s cpu %s after %.0f s" % (temp(), CPU[0], time.time()-t)); waited += time.time()-t; return
    if g < hot: return
    while temp() > ok and time.time()-t < limit: time.sleep(3)
    waited += time.time()-t
def guard(rr):
    f = rr.score; threading.Thread(target=_watch, daemon=True).start()
    def score(q, texts): wait(); return f(q, texts)
    rr.score = score; return rr
if __name__ == "__main__": print("GPU %s C, CPU %s C" % (temp(), cpu())); print(LOG.read_text(encoding="utf-8")[-600:] if LOG.exists() else "no overheating so far")

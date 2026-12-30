"""A model answers saved prompts (swap packs, or Hybrid/HR prompts for a second answer model).
replay.py --stage S --model glm|claude --packs FILE --out DIR [--reps N] [--workers N]"""
import argparse, datetime as dt, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent
ap = argparse.ArgumentParser(); [ap.add_argument("--"+x, required=True) for x in ("stage", "model", "packs", "out")]; ap.add_argument("--reps", type=int, default=1); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
M = {"glm": "z-ai/glm-5.3-flash", "claude": "claude-sonnet-5-6"}[a.model]
os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), V3_STAGE=a.stage)
if a.model != "claude":
    P = json.loads((W/"datasets_v2/test_freeze/reader_pins.json").read_text(encoding="utf-8"))["pins"]; os.environ["OPENROUTER_PROVIDER_PINS"] = json.dumps({M: P[M]})
sys.path[:0] = [str(H/"code"), str(H)]
from ragbench.config import load_config
from ragbench.contracts import answer_num_predict
from types import SimpleNamespace as NS
cfg = load_config(); rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).is_file() else []
packs = rd(a.packs); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); F = out/("%s_%s.jsonl" % (Path(a.packs).stem, a.model)); TL = threading.local(); L = threading.Lock(); STOP = threading.Event()
if a.model == "claude": import claude_money as CM
else:
    import money; money.install(); from ragbench.llm import Ledger; from ragbench.tools import reader_replay as RR
def ask(msgs, npred):
    if a.model == "claude":
        d = CM.ask(M, [m for m in msgs if m["role"] != "system"], npred+3000, system="\n".join(m["content"] for m in msgs if m["role"] == "system"), effort="low")
        if d["stop_reason"] != "end_turn": raise RuntimeError("stop_reason "+str(d["stop_reason"]))
        return "".join(b["text"] for b in d["content"] if b["type"] == "text").strip()
    if not hasattr(TL, "r"): TL.r = RR.make_reader(cfg, Ledger(path=str(out/("ledger_%d.jsonl" % threading.get_ident()))), "openrouter:"+M, 7)
    return (TL.r.chat(msgs, purpose="answer", phase="query", approach="replay", num_predict=npred).text or "").strip()
st = {}
for r in rd(F): k = (r["approach"], r["question_id"], r["replicate"]); ok, n = st.get(k, (0, 0)); st[k] = (ok or not r["error"], n+__import__("offline").counts(r["error"]))
def cell(p, rep):
    if STOP.is_set(): return
    t0 = time.time(); err = None; text = ""
    for i in range(3 if a.model == "claude" else 1):       # the OpenRouter reader has its own retries
        try: text = ask(p["messages"], answer_num_predict(NS(answer_format=p["answer_format"]), cfg)); err = None if text else "empty answer"; break
        except Exception as e: err = "%s: %s" % (type(e).__name__, str(e)[:300]); time.sleep(5*2**i)
    ident = {"experiment_id": Path(a.packs).stem, "question_id": p["question_id"], "pool_id": p["pool_id"], "method": p["approach"], "options": {}, "reader": {"chat": M}, "replicate": rep, "setting": p["setting"]}
    ident["rid"] = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20]
    rec = {k: p.get(k) for k in ("question_id", "approach", "pool_id", "setting", "source_group")}; rec.update(replicate=rep, error=err, answer_text=text, abstained=text == cfg.evidence["abstain_token"], latency_ms=round(1000*(time.time()-t0)), meta={"identity": ident, "answer_format": p["answer_format"]}, ts=dt.datetime.now().isoformat(timespec="seconds"))
    with L:
        with open(F, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False)+"\n")
todo = [(p, r) for r in range(a.reps) for p in packs if not st.get((p["approach"], p["question_id"], r), (0, 0))[0] and st.get((p["approach"], p["question_id"], r), (0, 0))[1] < 2]
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    for f in as_completed([ex.submit(cell, *c) for c in todo]):
        e = f.exception()
        if e is not None and not STOP.is_set(): STOP.set(); print("STOPPED:", type(e).__name__, e, flush=True)
R = rd(F); print(a.model, len(todo), "cells %.0fs" % (time.time()-t0), "errors", sum(bool(r["error"]) for r in R)); 
from offline import counts
G = [0 for p in packs for k in range(a.reps) for v in [[r["error"] for r in R if (r["approach"], r["question_id"], r["replicate"]) == (p["approach"], p["question_id"], k)]] if all(v) and sum(map(counts, v)) < 2]
print("still open", len(G)); sys.exit(3 if STOP.is_set() else 4 if G else 0)

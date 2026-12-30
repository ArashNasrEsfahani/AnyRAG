"""One runner for pilot and final test. All paid calls pass money.py.
  runner.py answer --stage pilot --questions F --pool LAW-fa --arms HYBRID,HR,AGENT --reps 3 --out DIR [--ids A,B] [--no-calls]
  runner.py judge  --stage judge1|judge2|pilot --judge 1|2 --questions F --runs DIR [--rep 0]
Finished cells are never run again. A cell that errors is retried once on the next start, then counts as wrong."""
import argparse, datetime as dt, hashlib, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--stage", required=True); ap.add_argument("--questions", required=True); ap.add_argument("--pool"); ap.add_argument("--arms")
ap.add_argument("--reps", type=int, default=1); ap.add_argument("--out"); ap.add_argument("--ids"); ap.add_argument("--no-calls", action="store_true"); ap.add_argument("--judge", type=int); ap.add_argument("--runs"); ap.add_argument("--rep", type=int); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--agent", default="glm"); ap.add_argument("--once", default="")      # --once: arms that run only once
a = ap.parse_args()
PINS = json.loads((W/"datasets_v2/test_freeze/reader_pins.json").read_text(encoding="utf-8"))["pins"]; GLM = "z-ai/glm-5.3-flash"
os.environ.update(RAGBENCH_CONFIG=str(H/"config_v3.yaml"), HF_HUB_OFFLINE="1", V3_STAGE=a.stage, OPENROUTER_PROVIDER_PINS=json.dumps({GLM: PINS[GLM]}))
os.environ.update(HF_HOME=str(Path.home()/".anyrag_v3/hf"), LEX8_IDX_DIR=str(W/"datasets_v2/lex8/idx"), LEX8_SYNTH_DIR=str(W/"datasets_v2/lex8/synth"))
os.environ.pop("READER_FALLBACK_ENV", None)
if "v3_" in Path(a.questions).name:      # the new test runs only after the final plan is fixed
    f = H/"PLAN_FIXED.sha256"
    if not f.exists() or f.read_text().split()[0] != hashlib.sha256((W/"ANALYSIS_PLAN_V3.md").read_bytes()).hexdigest(): sys.exit("REFUSED: analysis plan is not fixed")
sys.path[:0] = [str(H/"code"), str(H)]
import money; money.install()
from ragbench.config import load_config
from ragbench.llm import Ledger
from ragbench.tools import reader_replay as RR
cfg = load_config()
def rd(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).is_file() else []
def wr(p, r):
    with open(p, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False)+"\n"); f.flush()

class Infra(BaseException): pass     # local failure (search server, GPU): never shown to a model, never scored

def answer():
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import agent_v3 as A
    from types import SimpleNamespace as NS
    from ragbench.contracts import build_answer_messages, answer_num_predict, load_questions
    from ragbench.approaches.hybrid import HybridRetrieval
    from ragbench.approaches.budget_matrix import HR15500
    from ragbench.retrieval import rerank as R
    from ragbench.retrieval.hybrid import HybridIndex
    R.RERANK_DEFAULTS["model"] = str(Path.home()/".anyrag_v3/reranker")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); arms = a.arms.split(",")
    LOCAL = threading.RLock(); FILE = threading.Lock(); TL = threading.local(); STOP = threading.Event()   # LOCAL: one search or rerank at a time
    def rdr():
        if not hasattr(TL, "r"): TL.r = RR.make_reader(cfg, Ledger(path=str(out/("ledger_%s_%d.jsonl" % (a.pool, threading.get_ident())))), "openrouter:"+GLM, 7)
        return TL.r
    main_r = rdr(); A._OLL["c"] = main_r; rr = None; sel = {}
    if "LEX5B" in arms and len(arms) > 1: sys.exit("run LEX5B alone: its search model needs the graphics card")
    if a.agent != "glm":                                  # a Claude model plans, searches and answers; everything else is unchanged
        if arms != ["AGENT"]: sys.exit("--agent is only for the AGENT arm")
        import agent_claude; A.glm = agent_claude.make(a.agent)
    if set(arms) & {"HR", "HR15500", "AGENT"}:
        rr = R.get_reranker().load()
        if rr.device != "cuda": sys.exit("reranker is not on the GPU: %s" % rr.fallback)
        import cool; cool.guard(rr); memo = {}; score0 = rr.score                      # same question and texts: same scores, no second GPU pass
        def score(question, texts):
            k = hashlib.sha1(json.dumps([question, texts]).encode()).hexdigest()
            if k not in memo: memo[k] = score0(question, texts)
            return memo[k]
        rr.score = score
    class HR24000(HR15500): budget_chars = 24000          # only to list what the same search ranked next (swap filler)
    old_call = A.HrEnv.call
    def call(self, name, args):
        with LOCAL:
            try: o = old_call(self, name, args)
            except ValueError: raise                     # a bad tool call by the model: the model sees the message, as before
            except Exception as e: raise Infra("search: %s: %s" % (type(e).__name__, str(e)[:200]))
        if self.gpu and self.gpu[-1]["device"] != "cuda": raise Infra("reranker left the GPU")
        return o
    A.HrEnv.call = call
    qs = [q for q in load_questions(a.questions) if (getattr(q, "pool_id", None) or a.pool) == a.pool and (not a.ids or q.id in a.ids.split(","))]
    path = {x: out/("%s_%s.jsonl" % (x, a.pool)) for x in arms}; cache = {}; st = {}
    for x in arms:
        for r in rd(path[x]):
            k = (x, r["question_id"], r["replicate"]); ok, n = st.get(k, (0, 0)); st[k] = (ok or not r["error"], n+__import__("offline").counts(r["error"]))
            if x != "AGENT" and r.get("answer_messages"): cache[x, r["question_id"]] = (r["answer_messages"], r["trace"], r["evidence_chars"])
    def pack(x, q, qu, cs):                              # search has no randomness: one pack per question, read once per run
        with LOCAL:
            if (x, q.id) in cache: return cache[x, q.id]
            if x in ("SETR", "LEX5B"):                   # one model call picks the passages; the saved prompt is then answered like all others
                if x not in sel:
                    from ragbench.approaches.setr.approach import SetR
                    from ragbench.approaches.lex5b.approach import Lex5b
                    from ragbench.approaches.setr import approach as SA; from ragbench.approaches.lex5b import approach as LA
                    SA.SETR_DEFAULTS["deadline_s"] = 20.0; LA.LEX5B_DEFAULTS["deadline_s"] = 15.0      # plan, section 3: slow line here
                    o = sel[x] = {"SETR": SetR, "LEX5B": Lex5b}[x](cfg, client=main_r)
                    if x == "LEX5B":
                        o._prep(cs, A._HX["HR", qu.corpus_set])
                        if "cuda" not in str(type(o)._enc.device): raise Infra("LEX5B search model is not on the graphics card: %s" % type(o)._enc.device)
                    else: o._warm()
                o = sel[x]; got = {}; o.generate_answer = lambda query, ev: got.update(m=build_answer_messages(query, ev, cfg), n=ev.chars) or ""
                try:
                    with main_r.ledger.scope(phase="query", approach=x, question_id=q.id): res = o._answer(qu, NS(payload=A._HX["HR", qu.corpus_set], corpus=cs))
                except Exception as e: raise Infra("pack: %s: %s" % (type(e).__name__, str(e)[:200]))
                cache[x, q.id] = (got["m"], res.trace, got["n"]); return cache[x, q.id]
            f = {"rerank": True} if x == "HR" else {}
            ap_ = HR15500(cfg, client=main_r) if x == "HR15500" else HybridRetrieval(cfg, client=main_r, flags=f); ap_.reranker = rr; got = {}
            ap_.generate_answer = lambda query, ev: got.update(m=build_answer_messages(query, ev, cfg), n=ev.chars) or ""
            try:
                with main_r.ledger.scope(phase="query", approach=x, question_id=q.id): res = ap_._answer(qu, NS(payload=A._HX["HR", qu.corpus_set], corpus=cs))
            except Exception as e: raise Infra("pack: %s: %s" % (type(e).__name__, str(e)[:200]))
            tr = {k: res.trace.get(k) for k in ("top", "offered", "evidence_items", "last_item_cut", "params")}; ri = res.trace.get("rerank") or {}
            if x != "HYBRID" and ri.get("device") != "cuda": raise Infra("reranker left the GPU")
            if x == "HR":
                w = HR24000(cfg, client=main_r); w.reranker = rr; g2 = {}; w.generate_answer = lambda query, ev: g2.update(t=ev.text) or ""
                try:
                    with main_r.ledger.scope(phase="query", approach="HR-wide", question_id=q.id): w._answer(qu, NS(payload=A._HX["HR", qu.corpus_set], corpus=cs))
                except Exception as e: raise Infra("wide pack: %s: %s" % (type(e).__name__, str(e)[:200]))
                tr["wide"] = g2["t"]
            tr["rerank_ms"] = ri.get("ms"); cache[x, q.id] = (got["m"], tr, got["n"]); return cache[x, q.id]
    def cell(x, rep, q):
        if STOP.is_set(): return
        qu = A.make_query(q, a.pool, cfg); t0 = time.time()
        rec = {"question_id": q.id, "approach": x, "replicate": rep, "setting": qu.setting, "q_lang": qu.q_lang, "d_lang": qu.d_lang, "corpus": qu.corpus, "corpus_set": qu.corpus_set, "pool_id": a.pool, "error": None, "trace": {}}
        with LOCAL:
            cs = A.corpus_set(qu.corpus_set, cfg); key = ("HR", qu.corpus_set)
            if key not in A._HX: A._HX[key] = HybridIndex.load(cs, cfg, client=main_r, refresh_vectors=False)
            if not A._HX[key].dense_complete: raise Infra("index has no complete vectors")
        try:
            if x == "AGENT":
                if a.no_calls: return
                qu, ev, an, msgs, npred, tr, _ = A.run_agent("HYBRID_AGENT", q, a.pool, cfg, "rep%d" % rep); text = an["text"] or ""; rec["trace"] = tr; rec["evidence_chars"] = ev.chars
            else:
                msgs, rec["trace"], rec["evidence_chars"] = pack(x, q, qu, cs); npred = answer_num_predict(qu, cfg)
                if a.no_calls: print(x, q.id, rec["evidence_chars"], "%.1fs" % (time.time()-t0), flush=True); return
                r = rdr()
                with r.ledger.scope(phase="query", approach=x, question_id=q.id): text = r.chat(msgs, purpose="answer", num_predict=npred).text or ""
            rec["answer_messages"] = msgs
            if not text.strip(): raise RuntimeError("empty answer")
        except Exception as e:
            text = ""; rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        ident = {"experiment_id": Path(a.questions).stem, "question_id": q.id, "pool_id": a.pool, "method": x, "options": {}, "reader": {"chat": "openrouter/"+GLM if a.agent == "glm" else "anthropic/"+a.agent}, "replicate": rep, "setting": qu.setting}
        ident["rid"] = hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20]
        rec.update(answer_text=text, abstained=text.strip() == cfg.evidence["abstain_token"], latency_ms=round(1000*(time.time()-t0)), workers=a.workers, meta={"identity": ident, "answer_format": qu.answer_format}, ts=dt.datetime.now().isoformat(timespec="seconds"))
        with FILE: wr(path[x], rec); print(x, rep, q.id, "ERR "+rec["error"] if rec["error"] else "ok", "%.1fs" % (rec["latency_ms"]/1000), flush=True)
    todo = []
    for rep in range(a.reps):
        for i, q in enumerate(qs):
            k0 = (i+rep) % len(arms)
            for x in arms[k0:]+arms[:k0]:
                if rep and x in a.once.split(","): continue
                ok, bad = st.get((x, q.id, rep), (0, 0))
                if not ok and bad < 2: todo.append((x, rep, q))
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        fs = [ex.submit(cell, *c) for c in todo]
        for f in as_completed(fs):
            e = f.exception()
            if e is not None and not STOP.is_set(): STOP.set(); print("STOPPED:", type(e).__name__, e, flush=True); err = e
    print("%s %s: %d cells, %.0fs, OpenRouter total $%.4f" % (a.pool, a.arms, len(todo), time.time()-t0, money.totals()[0]), flush=True)
    bad = [c for c in todo if not any(r["question_id"] == c[2].id and r["replicate"] == c[1] and not r["error"] for r in rd(path[c[0]]))]
    print("MISSING %d of %d answers" % (len(bad), len(todo)) if bad else "all answers present", flush=True)
    if STOP.is_set(): sys.exit(3)

def judge():
    from ragbench.tools import judge_multi as JM
    J = {1: ("openai/gpt-oss-120b", "deepinfra/bf16", json.loads((W/"datasets_v2/test_freeze/judge_pin.json").read_text())["sent_params"]), 2: ("mistralai/mistral-large-2512", "mistral/zdr", None)}[a.judge]
    if J[2] is None:
        import requests; e = [x for x in requests.get("https://openrouter.ai/api/v1/models/%s/endpoints" % J[0], timeout=30).json()["data"]["endpoints"] if x["tag"] == J[1]][0]; J = (J[0], J[1], e["supported_parameters"])
    os.environ["OPENROUTER_PROVIDER_PINS"] = json.dumps({J[0]: {"provider": J[1], "params": J[2]}})
    led = Ledger(path=str(Path(a.runs)/("judge%d_ledger.jsonl" % a.judge))); cl = RR.make_reader(cfg, led, "openrouter:"+J[0], 3)
    qs = {q["id"]: q for q in rd(a.questions)}; best = {}
    for f in Path(a.runs).glob("*_*.jsonl"):
        if "ledger" in f.name: continue
        for r in rd(f):
            if r["question_id"] in qs and not r["error"] and (a.rep is None or r["replicate"] == a.rep): best[r["meta"]["identity"]["rid"]] = r
    s = JM.judge_records(best, qs, cl, J[0], Path(a.runs)/("judge%d" % a.judge), ledger=led, provider_pin=J[1], max_attempts=3); print(s, "total $%.4f" % money.totals()[0])
{"answer": answer, "judge": judge}[a.cmd]()

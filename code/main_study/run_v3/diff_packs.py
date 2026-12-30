"""Free check of the restored setup: rebuild the reader prompts of the OLD test on this PC and compare them with the saved ones.
No model answer is requested. py check_packs.py HYBRID|HR [n per pool]"""
import glob, json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent
os.environ["RAGBENCH_CONFIG"] = str(H/"config_v3.yaml"); os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(H/"code"))
from ragbench.config import load_config
from ragbench.contracts import *            # noqa
from ragbench.contracts import Query, Setting, answer_format, load_questions, build_answer_messages
from ragbench.corpus.registry import load_set, set_name_for
from ragbench.pools import load_pool, resolve_pool_path
from ragbench.llm import Ledger, OllamaClient
from ragbench.approaches.hybrid import HybridRetrieval
from ragbench.retrieval.hybrid import HybridIndex
from ragbench.retrieval import rerank as R
from types import SimpleNamespace as NS
BAD = {i for f in glob.glob(str(H/"check_HYBRID_*.json")) for i, ok in json.load(open(f)) if not ok}
arm, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 99
cfg = load_config(); cl = OllamaClient(cfg, ledger=Ledger(path=str(H/"check_ledger.jsonl")))
flags = {"rerank": True} if arm == "HR" else {}
P = W/"datasets_v2/test_run/packs"/("HYBRID_rerank-0c0612fe" if arm == "HR" else "HYBRID")
rr = R.CrossEncoderReranker(model=str(H/"reranker")).load() if arm == "HR" else None
if rr: print("reranker on", rr.device, rr.fp16, rr.fallback)
sets = {}; tot = same = sset = 0; out = []
for pid in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("LAW-fa", "LAW-en", "RPT-fa", "BOOK-fa", "BOOK-en", "RPT-en")):
    s = Setting.parse("fa-fa" if pid.endswith("fa") else "en-en"); m = k = z = 0; t0 = time.time()
    for q in load_questions(W/"datasets_v2/test_freeze/questions"/("test_v2run_%s.jsonl" % pid))[:n]:
        if q.id not in BAD: continue
        sn = set_name_for(q.corpus, s.d_lang)
        if sn not in sets:
            cs = load_set(sn, cfg); sets[sn] = (cs, HybridIndex.load(cs, cfg, client=cl, refresh_vectors=False)); assert sets[sn][1].dense_complete
        cs, hx = sets[sn]; pool = load_pool(resolve_pool_path(pid, cfg))
        qu = Query(question_id=q.id, text=q.text(s.q_lang), q_lang=s.q_lang, d_lang=s.d_lang, setting=s.name, corpus=q.corpus, corpus_set=sn,
                   doc_scope=pool.mask(q.scope(s.d_lang), sn), answer_format=answer_format(q), pool_id=pid)
        a = HybridRetrieval(cfg, client=cl, flags=flags); a.reranker = rr; got = {}
        a.generate_answer = lambda query, ev: got.update(m=build_answer_messages(query, ev, cfg)) or ""
        with cl.ledger.scope(phase="query", approach=arm, question_id=q.id):
            a._answer(qu, NS(payload=hx, corpus=cs))
        old = json.load(open(P/("%s__%s.json" % (q.id, s.name)), encoding="utf-8"))["messages"]
        assert old[0] == got["m"][0], "system prompt differs"
        k += 1; e = old == got["m"]; m += e
        if not e:
            import re, difflib
            sp = lambda t: re.split(r"\n\n(?=\[\d+\] )", t.rsplit("\n\nQuestion: ", 1)[0])
            A, B = [re.sub(r"^(Evidence:\n)?\[\d+\] ", "", x) for x in sp(old[1]["content"])], [re.sub(r"^(Evidence:\n)?\[\d+\] ", "", x) for x in sp(got["m"][1]["content"])]
            print(q.id, "n", len(A), len(B), "order old->new", [B.index(x) if x in B else "x" for x in A], "last cut", len(A[-1]), len(B[-1]), "tail same", old[1]["content"].rsplit("Question: ",1)[1] == got["m"][1]["content"].rsplit("Question: ",1)[1])
        f = lambda t: set(x.split("\n", 1)[-1][:200] for x in __import__("re").split(r"\n\n\[\d+\] ", t))
        z += f(old[1]["content"]) == f(got["m"][1]["content"]); out.append([q.id, e])
    print(pid, k, flush=True)



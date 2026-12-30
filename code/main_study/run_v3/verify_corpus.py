"""Rebuild every document of the six pools' sets from corpus/extracted and compare it, field by field, with the document saved
when the old indexes were built. Only if ALL are equal, the saved fingerprints are reused (the fingerprint contains file dates)."""
import json, os, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; W = H.parent
os.environ["RAGBENCH_CONFIG"] = str(H/"config_v3.yaml"); sys.path.insert(0, str(H/"code"))
from ragbench.config import load_config
from ragbench.corpus import registry as R
cfg = load_config(); res = {}; bad = []
def cmp(cfg_, doc_dir, doc_id, corpus, lang, title, pair_id, alignment, rebuild, allow_partial=False):
    d = R.extracted.build_extracted(doc_dir, doc_id, corpus, lang, title=title, pair_id=pair_id, alignment=alignment, rows_per_unit=cfg.corpora["table_rows_per_unit"])
    tmp = H/("tmp_doc_%d.json" % os.getpid()); d.save(tmp); new = json.loads(tmp.read_text(encoding="utf-8")); p = W/"corpus/docs"/(doc_id+".json")
    if not p.is_file(): bad.append((doc_id, "no saved copy")); return d
    old = json.loads(p.read_text(encoding="utf-8"))
    for x in (old, new):      # same file, other drive: only the project folder prefix may differ
        if isinstance(x.get("source"), str): x["source"] = x["source"].replace("\\", "/").replace("D:/KareOne/RAG Paper/", "").replace("D:/RAG Paper/", "").replace("I:/Backups/RAG Paper/", "")
    if old.get("source") != new.get("source"): print("SOURCE", old.get("source"), "|", new.get("source"))
    diff = [k for k in set(old)|set(new) if k != "meta" and old.get(k) != new.get(k)]
    diff += ["meta."+k for k in set(old["meta"])|set(new["meta"]) if k not in ("fingerprint", "cfg_rows") and old["meta"].get(k) != new["meta"].get(k)]
    if diff: bad.append((doc_id, diff))
    res[doc_id] = old["meta"]["fingerprint"]; return d
R._load_extracted_doc = cmp; t = time.time()
for s in sys.argv[1:]:   # an empty set must fail
    n = len(res); R.load_set(s, cfg, rebuild=True) if "rebuild" in R.load_set.__code__.co_varnames else R.load_set(s, cfg)
    print(s, len(res)-n, "docs", "%.0fs" % (time.time()-t), "different:", len(bad), flush=True)
if not res: bad.append(("ALL", "no document loaded"))
print(bad[:10])
f = H/("saved_fp_%s.json" % "_".join(sys.argv[1:])); old = {}
if not bad: old.update(res); f.write_text(json.dumps(old, indent=0))

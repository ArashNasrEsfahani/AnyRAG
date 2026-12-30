"""One small client for any model: OpenRouter (money.py guard) or Claude (claude_money.py guard). .chat() fits judge_multi and the reader replay."""
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
def _key():
    for l in open(H.parent.parent/".env", encoding="utf-8"):
        if l.startswith("OPENROUTER_API_KEY"): return l.split("=", 1)[1].strip().strip('"').strip("'")
class Client:
    def __init__(self, model, effort="low", extra=2500, tries=4):
        self.m, self.effort, self.extra, self.tries = model, effort, extra, tries; self.log = []
        if model.startswith("claude-"): import claude_money; self.cm = claude_money
        else:
            import money, requests; money.install(); self.s = requests.Session(); self.k = _key()
    def chat(self, messages, purpose=None, num_predict=400, **_):
        for i in range(self.tries):
            try: return self._one(messages, num_predict+self.extra)
            except Exception as e:
                err = e
                if any(x in str(e) for x in ("HTTP 400", "HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")): raise
                time.sleep(4*2**i)
        raise err
    def _one(self, messages, mt):
        t = time.time()
        if self.m.startswith("claude-"):
            d = self.cm.ask(self.m, [x for x in messages if x["role"] != "system"], mt, system="\n".join(x["content"] for x in messages if x["role"] == "system") or None, effort=self.effort)
            if d["stop_reason"] == "refusal": raise RuntimeError("refusal")
            u = d["usage"]; r = NS(text="".join(b["text"] for b in d["content"] if b["type"] == "text"), provider="Anthropic", served=d["model"], prompt_tokens=u["input_tokens"], completion_tokens=u["output_tokens"], done_reason=d["stop_reason"], cost_usd=None)
        else:
            b = {"model": self.m, "messages": messages, "max_tokens": mt, "usage": {"include": True}, "reasoning": {"effort": self.effort}, "provider": {"data_collection": "deny"}}
            x = self.s.post("https://openrouter.ai/api/v1/chat/completions", json=b, headers={"Authorization": "Bearer "+self.k}, timeout=(15, 240))
            d = x.json() if x.content else {}
            if x.status_code != 200 or not d.get("choices"): raise RuntimeError("HTTP %d %s" % (x.status_code, str(d.get("error"))[:200]))
            u = d.get("usage") or {}; r = NS(text=d["choices"][0]["message"].get("content") or "", provider=d.get("provider"), served=d.get("model"), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"), done_reason=d["choices"][0].get("finish_reason"), cost_usd=u.get("cost"))
        r.ms = round(1000*(time.time()-t)); self.log.append((r.prompt_tokens, r.completion_tokens, r.cost_usd, r.ms)); return r

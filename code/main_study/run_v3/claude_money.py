"""Claude calls with their own hard limit: 70.00 USD in total. Separate from the 9.00 USD OpenRouter limit.
Same reserve/settle rules as money.py: worst case reserved first, a call with an unknown result stays counted in full.
The key is read from the home folder, never from the project, and never printed."""
import importlib.util, json, os
from pathlib import Path
H = Path(__file__).resolve().parent; KEY = Path.home()/".anyrag_v3"/"claude_key"
_s = importlib.util.spec_from_file_location("claude_money_core", H/"money.py"); M = importlib.util.module_from_spec(_s); _s.loader.exec_module(M)
M.TOTAL = 70.00; M.STAGES = {"claude": 70.00}; M.FILE = Path(os.environ.get("V3_CLAUDE_MONEY_FILE") or H/"claude_money.jsonl"); M.PRICES = H/"claude_prices.json"
def ask(model, messages, max_tokens, system=None, effort="medium", timeout=300, **extra):
    """One Messages API call. -> response dict. Raises on an HTTP error; the caller decides about retries."""
    import requests
    body = dict(model=model, max_tokens=max_tokens, messages=messages, output_config={"effort": effort}, **extra)
    if system: body["system"] = system
    P = json.loads(M.PRICES.read_text())[model]
    t = M.reserve({"model": model, "max_tokens": max_tokens, "messages": [messages, system], "tools": extra.get("tools")}, stage="claude")
    r = requests.post("https://api.anthropic.com/v1/messages", json=body, timeout=timeout,
                      headers={"x-api-key": KEY.read_text().strip(), "anthropic-version": "2023-06-01"})
    d = M._json(r); u = (d or {}).get("usage") or {}
    if r.status_code == 200 and "output_tokens" in u:     # cache writes priced at 2x input, the dearest kind
        inp = u["input_tokens"]+2*(u.get("cache_creation_input_tokens") or 0)+(u.get("cache_read_input_tokens") or 0)
        u = {"cost": inp*P[0]+u["output_tokens"]*P[1], "prompt_tokens": u["input_tokens"], "completion_tokens": u["output_tokens"]}
    else: u = {}
    M.settle(t, r.status_code, {"usage": u})
    if r.status_code != 200: raise RuntimeError("HTTP %d %s" % (r.status_code, ((d or {}).get("error") or {}).get("message", "")[:200]))
    return d
if __name__ == "__main__": print("Claude: spent %.4f of %.2f" % (M.totals()[0], M.TOTAL))

"""Claude as the search agent: the same loop, tools, limits and instructions as agent_v3; only the model call is translated.
Forced tool choice does not exist on these models, so the forced last turn relies on the instruction the loop already adds."""
import json
import agent_v3 as A
import claude_money as CM
LOG = []
def to_claude(msgs):
    sysm = "\n".join(m["content"] for m in msgs if m["role"] == "system"); out = []
    def add(role, blocks):
        if out and out[-1]["role"] == role: out[-1]["content"] += blocks
        else: out.append({"role": role, "content": blocks})
    for m in msgs:
        if m["role"] == "system": continue
        if m["role"] == "tool": add("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or "(empty)"}]); continue
        b = [{"type": "text", "text": m["content"]}] if (m.get("content") or "").strip() else []
        for t in m.get("tool_calls") or []: b.append({"type": "tool_use", "id": t["id"], "name": t["function"]["name"], "input": json.loads(t["function"]["arguments"] or "{}")})
        add(m["role"], b or [{"type": "text", "text": "(no text)"}])
    return sysm, out
def make(model, effort="low"):
    import time
    def call(messages, *, cfg, purpose, ctx, num_predict=None, max_tokens=None, tools=None, tool_choice=None):
        s, m = to_claude(messages); kw = {}
        if tools: kw["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""), "input_schema": t["function"]["parameters"]} for t in tools]
        for i in range(5):
            t0 = time.time()
            try: d = CM.ask(model, m, int(max_tokens or num_predict+3000), system=s or None, effort=effort, **kw); break
            except RuntimeError as e:
                if "HTTP 4" in str(e) and "HTTP 429" not in str(e) or i == 4: raise
            except OSError:
                if i == 4: raise
            time.sleep(5*2**i)
        if d["stop_reason"] == "refusal": raise RuntimeError("refusal")
        u = d["usage"]; tc = [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}} for b in d["content"] if b["type"] == "tool_use"]
        row = dict(ctx, purpose=purpose, model=d["model"], prompt_tokens=u["input_tokens"], completion_tokens=u["output_tokens"], finish=d["stop_reason"], n_tool_calls=len(tc), wall_ms=round(1000*(time.time()-t0)), ok=True); LOG.append(row); A._log(row)
        return dict(text="".join(b["text"] for b in d["content"] if b["type"] == "text").strip(), tool_calls=tc, finish=d["stop_reason"], row=row)
    return call

"""Sets reservations older than 30 minutes that never got a reply to 0, but only if OpenRouter's own total agrees that they were not billed."""
import json, os, re, time, urllib.request, money
from pathlib import Path
k=next(m.group(1) for f in ("../../.env","../.env",".env","../../ragbench/.env") if Path(f).exists() for m in [re.search(r"OPENROUTER_API_KEY\s*=\s*['\"]?([^\s'\"]+)",Path(f).read_text(encoding="utf-8"))] if m)
real=json.load(urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/key",headers={"Authorization":"Bearer "+k}),timeout=20))["data"]["usage_weekly"]
with money._lock():
    c={r["id"]:r for r in money._rows()}; old=[r for r in c.values() if r["state"]=="reserved" and time.time()-int(r["id"].split("-")[0])/1e9>1800]
    tot=sum(r["usd"] for r in c.values()); s=sum(r["usd"] for r in old); live=sum(r["usd"] for r in c.values() if r["state"]=="reserved")-s
    print("counter %.4f, unanswered %.4f, in flight %.4f, OpenRouter %.4f"%(tot,s,live,real))
    if old and tot-s>=real-.03:
        for r in old: money._add(dict(r,usd=0.0,state="not billed"))
        print("released",len(old))
    else: print("nothing changed")

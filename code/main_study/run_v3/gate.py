"""gate.py DIR POOL ARM:REPS,...  exit 1 = this part is finished, nothing to load. Otherwise waits (at most 4 min) for 1.6 GB of free memory, exit 0."""
import ctypes, json, sys, time
from pathlib import Path
from offline import counts
H=Path(__file__).resolve().parent; d,p,arms=sys.argv[1:]; rd=lambda f:[json.loads(l) for l in open(f,encoding="utf-8") if l.strip()] if f.exists() else []
ids=[q["id"] for q in rd(H/"questions"/("v3_%s.jsonl"%p))]; todo=0
for a in arms.split(","):
    x,k=a.split(":"); st={}
    for r in rd(H/"final"/d/("%s_%s.jsonl"%(x,p))): st.setdefault((r["question_id"],r["replicate"]),[]).append(r["error"])
    for i in ids:
        for n in range(int(k)): v=st.get((i,n),[]); todo+=all(v) and sum(map(counts,v))<2
if not todo: print("finished before:",d,p,arms,flush=True); sys.exit(1)
class M(ctypes.Structure): _fields_=[("n",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in ("tp","ap","tf","af","tv","av","ae")]
def free(): m=M(); m.n=ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap/2**30
t=time.time()
while free()<1.6 and time.time()-t<240: time.sleep(10)
print("open",todo,d,p,"free memory %.1f GB after %.0fs"%(free(),time.time()-t),flush=True)

"""How much do 1, 2 or 3 runs change the spread of test A (old data)? Writes nothing."""
import io,contextlib,itertools,shutil
from pathlib import Path
src=open("power.py",encoding="utf-8").read().replace('Path("power.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))','').replace('sims=20000','sims=2000')
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src.replace("Path(__file__)","Path('power.py')"),"p","exec"))
K=[q for q in Q if len(hy.get(q,[]))>=3 and len(hr.get(q,[]))>=3]; print("questions with 3 runs of both",len(K))
for n in (1,2,3):
    sd=np.mean([np.std([np.mean([hr[q][i] for i in c])-np.mean([hy[q][i] for i in c]) for q in K],ddof=1) for c in itertools.combinations(range(3),n)])
    print(n,"runs: sd %.1f pp, smallest difference found with 80%% probability at .05: %.1f pp, at .025: %.1f pp"%(100*sd,100*(1.96+.8416)*sd*np.sqrt(1.25/300),100*(2.2414+.8416)*sd*np.sqrt(1.25/300)))
print("answers whose score changed between runs: hybrid %d, HR %d of %d"%(sum(len(set(hy[q]))>1 for q in K),sum(len(set(hr[q]))>1 for q in K),len(K)))

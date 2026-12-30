# After the full runs, in the order of the plan. Every step is resumable; a failed check stops the chain.
cd "/d/RAG Paper/work/run_v3"; export PYTHONIOENCODING=utf-8 TEMP='D:\anyrag_tools\tmp' TMP='D:\anyrag_tools\tmp'; P=~/.anyrag_v3/env/Scripts/python; Q=questions/v3_all.jsonl; set -o pipefail
go(){ for t in 1 2 3 4 5 6; do $P replay.py "$@" && return 0; sleep 30; done; echo "STOP: replay $*"; exit 1; }
until grep -q "ALL DONE" final/go.log; do sleep 20; done
for t in 1 2 3 4 5 6; do $P check_complete.py && break; [ $t = 6 ] && { echo "STOP: runs incomplete"; exit 1; }
 echo "asking open answers again, pass $t"; sleep 60; bash final/go.sh >> final/go_again.log 2>&1; done
$P swap_build.py $Q final/glm final/swap.jsonl && $P nodoc_build.py final/glm final/nodoc.jsonl && $P r1_build.py final/glm final/r1.jsonl || { echo "STOP: build failed"; exit 1; }
go --stage swap --model glm --packs final/swap.jsonl --out final/replay --reps 2 --workers 6
go --stage secondary --model glm --packs final/nodoc.jsonl --out final/replay --reps 1 --workers 6
go --stage swap --model claude --packs final/r1.jsonl --out final/replay --reps 1 --workers 6
go --stage swap --model claude --packs final/swap.jsonl --out final/replay --reps 1 --workers 6
$P judge_team.py --stage judges --questions $Q --runs $(ls final/glm/*_*.jsonl | grep -v ledger) final/sonnet/AGENT_*.jsonl final/replay/swap_glm.jsonl final/replay/nodoc_glm.jsonl final/replay/r1_claude.jsonl final/replay/swap_claude.jsonl --out final/judge --workers 8 && sleep 30 && $P judge_team.py --stage judges --questions $Q --runs $(ls final/glm/*_*.jsonl | grep -v ledger) final/sonnet/AGENT_*.jsonl final/replay/swap_glm.jsonl final/replay/nodoc_glm.jsonl final/replay/r1_claude.jsonl final/replay/swap_claude.jsonl --out final/judge --workers 8 || { echo "STOP: judging"; exit 1; }
py -3 analyze_v3.py $Q final/analysis.json final/judge/final.jsonl && py -3 extra_v3.py $Q final final/judge/final.jsonl final/extra.json; echo AFTER DONE

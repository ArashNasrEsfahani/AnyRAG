# Swap, extra runs and scoring for every collection as soon as its runs are finished; after the last one the full chain (after.sh) checks everything.
# Nothing here shows accuracy; the analysis runs only at the end. All steps skip what exists.
cd "/d/RAG Paper/work/run_v3"; export PYTHONIOENCODING=utf-8 TEMP='D:\anyrag_tools\tmp' TMP='D:\anyrag_tools\tmp'; P=~/.anyrag_v3/env/Scripts/python; Q=questions/v3_all.jsonl; R=final/ready
until grep -q "ALL DONE" final/go.log; do
 if py -3 ready.py; then
  $P swap_build.py $Q $R/glm final/swap.jsonl && $P nodoc_build.py $R/glm final/nodoc.jsonl && $P r1_build.py $R/glm final/r1.jsonl || { echo "STOP: build failed"; exit 1; }
  $P replay.py --stage swap --model glm --packs final/swap.jsonl --out final/replay --reps 2 --workers 6
  $P replay.py --stage secondary --model glm --packs final/nodoc.jsonl --out final/replay --reps 1 --workers 6
  $P replay.py --stage swap --model claude --packs final/r1.jsonl --out final/replay --reps 1 --workers 6
  $P replay.py --stage swap --model claude --packs final/swap.jsonl --out final/replay --reps 1 --workers 6
  $P judge_team.py --stage judges --questions $Q --runs $(ls $R/glm/*_*.jsonl) $R/sonnet/AGENT_*.jsonl final/replay/swap_glm.jsonl final/replay/nodoc_glm.jsonl final/replay/r1_claude.jsonl final/replay/swap_claude.jsonl --out final/judge --workers 8
  echo "EARLY PASS DONE $(date +%H:%M)"
 fi
 sleep 30
done
bash final/after.sh

# one collection after the other (one index in memory); both Claude agents for each collection
cd "/d/RAG Paper/work/run_v3"; export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1 TEMP='D:\anyrag_tools\tmp' TMP='D:\anyrag_tools\tmp'
Q=../datasets_v2/test_freeze/questions/test_v2judge_all.jsonl
for p in LAW-fa LAW-en RPT-fa BOOK-fa BOOK-en RPT-en; do ids=$(py -3 -c "import json;print(','.join(json.load(open('bakeoff/agent/ids.json'))['$p']))" | tr -d '\r')
 for m in claude-sonnet-5-6 claude-opus-5-6; do ~/.anyrag_v3/env/Scripts/python -u runner.py answer --stage bakeoff --questions $Q --pool $p --arms AGENT --reps 1 --agent $m --out bakeoff/agent/$m --ids "$ids" --workers 4; done; done
echo ALL DONE

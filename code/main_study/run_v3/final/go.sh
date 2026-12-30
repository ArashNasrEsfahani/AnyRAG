# The full runs on the new questions. Resumable: finished answers are skipped. One collection in memory at a time.
cd "/d/RAG Paper/work/run_v3"; export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1 TEMP='D:\anyrag_tools\tmp' TMP='D:\anyrag_tools\tmp'; P=~/.anyrag_v3/env/Scripts/python
until curl -s -m 5 http://127.0.0.1:11434/api/version > /dev/null; do sleep 3; done
for p in LAW-fa LAW-en RPT-fa BOOK-fa BOOK-en RPT-en; do Q=questions/v3_$p.jsonl
 if py -3 gate.py glm $p HYBRID:2,HR:2,AGENT:2,HR15500:1,SETR:1; then $P -u runner.py answer --stage main --questions $Q --pool $p --arms HYBRID,HR,AGENT,HR15500,SETR --once HR15500,SETR --reps 2 --out final/glm --workers 5 || echo "FAILED glm $p"; fi
 if py -3 gate.py sonnet $p AGENT:1; then $P -u runner.py answer --stage main --questions $Q --pool $p --arms AGENT --agent claude-sonnet-5-6 --reps 1 --out final/sonnet --workers 5 || echo "FAILED sonnet $p"; fi
 if py -3 gate.py glm $p LEX5B:1; then $P -u runner.py answer --stage secondary --questions $Q --pool $p --arms LEX5B --reps 1 --out final/glm --workers 4 || echo "FAILED lex $p"; fi
done; echo ALL DONE

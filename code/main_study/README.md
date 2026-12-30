# Code for the evaluation set (322 questions, run on 25 and 26 December 2026)

These are the scripts as they ran. The planned analysis is in `ANALYSIS_PLAN_V3.md`; it was fixed before the first run
and was not registered publicly. The questions are in
[anyrag-benchmark](https://huggingface.co/datasets/ArashNasr/anyrag-benchmark) (`main_study/`), the answers, verdicts and
human scores in [anyrag-results](https://huggingface.co/datasets/ArashNasr/anyrag-results) (`main_study/`).

| Step | Script |
|---|---|
| Final question set | `testset_v3/select_final.py`, `testset_v3/revise.py`, `testset_v3/checks/` |
| Questions to the run format | `run_v3/convert.py` |
| Hybrid, HR, HR at 15,500 characters, SetR, Lex-RAG and the agent | `run_v3/runner.py`, `run_v3/agent_v3.py`, `run_v3/agent_claude.py` |
| Swap experiment | `swap_v3/swap.py`, `run_v3/swap_build.py`, `run_v3/replay.py` |
| No documents, second reader | `run_v3/nodoc_build.py`, `run_v3/r1_build.py`, `run_v3/replay.py` |
| Judge panel | `run_v3/judge_team.py` |
| Planned analysis | `run_v3/analyze_v3.py` |
| Descriptive results and tables | `run_v3/extra_v3.py`, `run_v3/reach_v3.py`, `run_v3/tables_v3.py`, `run_v3/cluster_check.py` |
| Human check | `run_v3/build_human*.py`, `run_v3/build_round2.py`, `run_v3/build_third.py`, `run_v3/human_check*.py`, `run_v3/pair_ci.py` |
| Choice of the models on old questions | `run_v3/bake_*.py`, `run_v3/cascade*.py`, `run_v3/rescore_*.py`, `swap_v3/power*.py` |
| Order of the runs | `run_v3/final/go.sh`, `early.sh`, `after.sh` |
| Spending limits | `run_v3/money.py`, `run_v3/claude_money.py` |

The pipelines themselves (retrieval, reranking, Lex-RAG, SetR, prompts) are in `code/ragbench/`. Two of its files were
changed for these runs; the changed copies are in `run_v3/ragbench_changes/`: the reranker loads in half precision, and
the document registry uses verified fingerprints.

## Repeat the analysis without any model call

1. Put `questions.jsonl` and `EXCLUDED.json` from the benchmark dataset (`main_study/`) into `testset_v3/final_v2/`, and
   write the SHA-256 sum of `questions.jsonl` into `testset_v3/final_v2/SHA256.txt`.
2. In this folder, run

```
py run_v3/convert.py
py run_v3/analyze_v3.py run_v3/questions/v3_all.jsonl analysis.json PATH/TO/anyrag-results/main_study/judge/final.jsonl
```

Run on the published verdicts, this gives the same `analysis.json` as the one in the results dataset.

To repeat the runs, the documents must be rebuilt first (see the main README), the two changed files copied into
`ragbench`, and the keys set. The API keys are read from `.env` and from the home folder and are not in this repository.
Some scripts keep the original Windows paths (`D:/RAG Paper`). In a few file headers and notes the wording was shortened;
the code is unchanged.

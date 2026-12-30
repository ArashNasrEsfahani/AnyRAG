# Analysis plan for the new test (final, 2026-12-25)

Status: final. Fixed on 2026-12-25 after a pilot on 18 old development questions and before any system ran on a new question.
The fingerprint of this file is in `run_v3/PLAN_FIXED.sha256`; the runner refuses the new questions if the file changes.
Models chosen 2026-12-25 on OLD questions only, before any run on the new test (`run_v3/bakeoff`):
- Answer model GLM-5.3-flash (main), Claude Sonnet 5.6 (second). Six models on 90 old questions, two judges: 61-69 correct; GLM 65-66, Opus 62-66.
- Embedding bge-m3 (complete evidence on 89 of 144 old questions; Qwen3 Embedding 8B 75). Reranker bge-reranker-v2-m3 (98 of 144; Voyage Rerank 3 104,
  sign test p=.18, too expensive for the agent; Cohere Rerank 5 Fast 99, Pro 93).
- Scoring team: section 3. Chosen by cost among teams that agree equally well with the authors within the error of 115 answers (kappa .64-.68).
- Search agents GLM and Sonnet, by budget, without a trial.
Anything not listed below is reported as post hoc.

## 1. Data
The checked and frozen version of `testset_v3/final_v2/questions.jsonl` (324: 300 answerable, 24 not; 8 replaced and 6
edited after the joint human check). Two are excluded before any run because their source is not in the search pool (`EXCLUDED.json`), so 322 are
used: 298 answerable (148 Persian, 150 English) and 24 not.
Primary analyses use the answerable questions. Correct refusals on the unanswerable ones are reported as counts only.

## 2. Questions and tests
| | Comparison | Role |
|---|---|---|
| A | reranker (HR) against plain hybrid, 6,000 characters | main, Holm over A and B |
| B | repeated search (hybrid-index agent) against HR at 6,000 | main, Holm over A and B |
| C1 | swap experiment, ADD against its control | main, Holm over C1 and C2 |
| C2 | swap experiment, control against REMOVE | main, Holm over C1 and C2 |

A/B and C are two separate families because they answer different questions (which setup is better; does evidence matter).
Secondary, no claim of significance: HR at 15,500 against the agent and against HR at 6,000 (budget check); Lex-RAG and
SetR-p+fill against HR; results by language, tier and genre; tokens, cost and time.
Robustness with Claude Sonnet 5.6 (secondary; the main results stay with GLM):
- R1 it answers the saved Hybrid and HR prompts once: does A keep its direction with another answer model?
- R2 it runs the same search agent once (same index, tool, limits and instructions): does B keep its direction?
- R3 it answers the swap packs once: do C1 and C2 keep their direction?
- R4 A and B rescored with each single judge.
No Claude model scores Claude's answers. Stated limit: Claude models (another version) helped to draft the questions, so R1-R3 are checks and
never replace a main result. Every check is reported, also if it disagrees.
No-documents run (secondary): GLM answers every question once without evidence, to see what it knows already.
Language (secondary, two tests with Holm): does the difference of A, and of B, change between Persian and English? Label
permutation over source groups. Expected from the old test: A is larger in English. Also reported per language: how many
incomplete hybrid packs each method completes, and how many complete packs it keeps. Languages rest on different documents,
so a difference is not proof of an effect of the language itself.

## 3. Runs and scoring
- Two complete runs of Hybrid, HR and the agent; one run of HR at 15,500, Lex-RAG and SetR-p+fill. A question's score is its mean over the two runs (0, 1/2 or 1).
- Scoring (`run_v3/judge_team.py`): two judges read every answer and a third settles disagreements, which equals a majority of three.
  GLM's answers: DeepSeek V4.1 Flash and Claude Haiku 5.5, settled by Claude Opus 5.6. Claude's answers: DeepSeek V4.1 Flash and GPT-6 Luna, settled
  by Gemini 3.7 Flash. Same rubric as the old test. Identical answers to a question are scored once. A and B are also shown for each judge alone.
- An answer without a majority after three attempts per judge is treated as both wrong and right; both results are shown,
  and a main test counts as passed only if it passes in both.
- The step in which a model picks passages may take 15 s in Lex-RAG and 20 s in SetR-p+fill (old test: 3 and 8 s), because the pilot line was slow
  (1 of 3 Lex-RAG calls timed out). After that they fall back to their own ranking, as before; the number of such cases is reported.
- Analysis code: `run_v3/analyze_v3.py`, tested on the pilot. An answer without a verdict counts once against and once for each difference.
- A system error is retried under the frozen retry rule and then counts as wrong.
- Human check: the same number of answers from every system, drawn at random, system names hidden. It estimates the error
  of the judge and does not replace verdicts in the main tests.

## 4. Test
Two-sided sign-flip test on the paired differences, flipped by source group (`source_group`; questions that share a source
move together), level .05 with Holm. The interval is a 95% bootstrap over source groups. Code: `swap_v3/swap.py`, `effect`.

## 5. Swap experiment
Base packs: HR at 6,000 characters. Packs with a complete evidence bundle go to REMOVE, the others to ADD.
Rules and constants are those in `swap_v3/swap.py`:
- ADD puts in the missing passages (with their text block, so a number keeps its label) in place of the lowest-ranked text.
  Its control puts unrelated text of the same length in the same place.
- REMOVE takes out the fewest items that break every bundle and puts unrelated text in their place. Its control does the
  same to as many items without evidence, the nearest in length.
- Unrelated text is what the same search ranked next. It holds no annotated evidence and no number of the answer.
- Pack and control may differ in length by at most 5%. Swaps that cannot be built are excluded and counted by reason.
- Two reader runs per pack; same reader, prompt and judge as above.
Limits, to be stated in the paper: REMOVE and its control change items at different ranks; unrelated text can still hold
unmarked evidence in words; the result concerns the annotated evidence, not any one pipeline.
Secondary: the same results without the questions that the reader answers correctly with no documents.

## 6. Power (`swap_v3/power.py`, from the old test's spread)
Smallest true difference found with 80% probability, 300 questions, allowance of 1.25 for shared sources:
| Test | at .05 | at .025 (Holm, first step) | Old difference |
|---|---|---|---|
| A (two runs, `power_runs.py`) | 6.8 pp | 7.5 pp | 7.8 pp |
| B | 8.7 pp | 9.5 pp | 10.7 pp (the agent ran once, so its spread is overstated) |
| C1, about 75 questions | - | at most 21 pp | not run |
| C2, about 195 questions | - | at most 13 pp | not run |
C uses a deliberately large spread (SD 0.6). A third run would lower the figures for A only to 6.5 and 7.2 pp (85 old questions with three runs), so two runs are used.
Old differences tend to shrink on new data: at a true 5 pp, A has about
46-59% and B about 27-37% power. A result that is not significant will be reported as inconclusive, not as "no difference".

## 7. Money
OpenRouter: 9.00 USD in total until submission; Claude: 70.00 USD; both enforced in code (`run_v3/money.py`, `claude_money.py`). If OpenRouter runs
short, Lex-RAG and SetR-p+fill are dropped first, then HR at 15,500. If Claude runs short, the order kept is: judging, R1, R3, R2.
The runs for A, B and C are kept. Dropped parts are reported.

## 8. Pilot (old development questions, reported, not part of any test)
18 questions, two runs: 236 answers, all with a verdict. 17 of 18 swaps could be built. ADD 8 of 10 right against 2 of 10 in its control; REMOVE 0 of 24
against 21 of 24. No rule of the swap was changed after the pilot. The pilot found an error in the runner (no HR answers), repaired before this
plan was fixed.

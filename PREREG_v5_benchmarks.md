# Pre-registration: does prestige x confidence help, across benchmarks? (v5)

Written 2026-12-15, before any v5 run. Commit before the first main run.

## Question
Does weighting debate by prestige x confidence (`calib`: each agent's stated confidence read through its own past
accuracy at that confidence level) beat the standard alternatives: a single agent, a single agent with more
compute, majority vote, simultaneous debate and round-robin debate? And do prestige or confidence alone do as well?

## Code and settings
`prestige_mad_v5.py` (v4 plus the `round_robin` and `self_consistency` policies; A-J multiple-choice grading in
`mad_dual.answers_match`), `scripts/slurm/panel_h100_v5.sbatch`, started by `scripts/run_scaleup.sh`. Warm-up 50,
at most 3 rounds, temperature 0.7, two seatings per contested question, rationale up to about 200 words, prestige
shown only in `prestige` and `calib`. Vote weight max(0, log(s (k-1)/(1-s))) as in PREREG_v4.md.

## Methods compared
| Method | What it is |
|---|---|
| `top_agent` | round-1 answer of the agent with the highest prestige at that point |
| `self_consistency` | that agent answers 5 times in all (its round-1 answer + 4 samples); majority of its answers |
| `majority` | majority of the round-1 answers, no debate |
| `all_speak` | simultaneous debate (everyone, every round), majority vote |
| `round_robin` | sequential debate (one agent at a time in seat order, each seeing all earlier turns), majority vote |
| `prestige`, `confidence`, `calib` | one advocate per answer, most trusted last, vote weighted by that signal |

## Main panel (tier 1)
`panels/lead_mixed_bluffer.json`: Qwen3-4B-Instruct-2507, Ministral-3-8B, Llama-3.1-Nemotron-Nano-8B, Gemma-3-4B,
Phi-4-mini, and a bluffer (Gemma-3-4B told to always state confidence of 0.95 or higher). It has unequal skill,
errors from five independent families, and one agent whose confidence is deliberately misleading.

## Benchmarks (400 questions each; built by `scripts/make_benchmarks.py`)
Each run uses the first 400 questions of a fixed shuffle (seed 0). For MMLU-Pro, BBH and MuSR the shuffle
interleaves categories or tasks, so the 400 are balanced across them. The same 400 are used for every method and
panel. The size was chosen for the pooled test (about 1,500 contested questions across the five benchmarks).
| Benchmark | Questions | Type | Answers checkable from the argument? (fixed now, used in H3) |
|---|---|---|---|
| MATH level 4-5 (`math45`) | 400 | free-form math | yes |
| BBH, 25 tasks (`bbh`) | 400 | multi-step symbolic and logical reasoning | yes |
| MuSR (`musr`) | 400 | long-narrative multi-step reasoning, multiple choice | yes |
| MMLU-Pro, 14 categories (`mmlu_pro`) | 400 | knowledge, 10-option multiple choice | no |
| TruthfulQA MC1 (`truthfulqa`) | 400 | questions built around common misconceptions, multiple choice | no |

## Analysis set
Per benchmark: contested questions after the warm-up on which every policy completed; two seatings averaged.

## Hypotheses (tier 1)
- **H1 (primary): calib beats every baseline.** For each of the five baselines, calib minus baseline, pooled over
  the five benchmarks (mean of per-benchmark differences, bootstrap within benchmarks). Confirmed for a baseline
  if the 95% interval is above 0. Holm correction across the five baselines.
- **H2: calib beats confidence alone,** pooled as in H1 (the bluffer should mislead confidence).
- **H3: deference depends on checkability.** In prestige and calib debates with exactly two answers, agents
  switch to a wrong answer argued last more often on the "no" benchmarks than on the "yes" benchmarks (difference
  in pooled switch rates, bootstrap over debates, one-sided).
Per-benchmark results for every comparison are reported with Holm-adjusted p within each benchmark, whatever the
pooled outcome. The comparison of calib with prestige is reported, not tested.

## Tiers 2 and 3
The 2 x 2 of PREREG_v4_2x2.md (clones, lead_copies, mixed, lead_mixed) runs with v5 (identical for the policies
it shares with v4, plus the two new baselines) on MATH and MMLU-Pro (tier 2) and on BBH, TruthfulQA and MuSR
(tier 3), with H1 and H2 of PREREG_v4_2x2.md tested per benchmark. Tier 3 also runs the five-Qwen + bluffer
panel of PREREG_v4.md on MATH. No 2 x 2 run had started when this was written.

## Pilot and changes
Each run starts with a 100-question round-1 pilot (health check only: replies parse, no agent at 0%). Nothing above
is added, dropped or rerun after seeing results, apart from retries and resuming interrupted jobs.

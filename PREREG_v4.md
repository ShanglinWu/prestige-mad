# Pre-registration: does prestige help, does confidence help, does prestige x confidence help? (v4)

Written 2026-12-04, before any v4 run. Commit this file before the main run so the date is on record.

## Why this run
The Gemini GPQA run (PREREG_clean.md) confirmed that prestige-weighted debate beats standard debate in a
mixed-skill panel, but it could not separate prestige from confidence: the strongest agent was also the most
confident. The open-model runs of 2026-11-24/25 had two problems: vote weights log(p/(1-p)) were negative for
every agent below 50% accuracy, and rationales were capped at 60 words. Re-scoring those transcripts
(exploratory) suggested prestige helps when one agent is clearly more reliable. This run fixes both problems
and adds a deliberately overconfident agent so that prestige and confidence point in different directions.

## Setup (fixed)
- **Code:** `prestige_mad_v4.py`, `scripts/run_prestige_v4.sh` / `scripts/slurm/panel_h100_v4.sbatch`.
- **Main panel** (`panels/qwen_peers_bluffer.json`): Qwen2-7B, Qwen2.5-7B, Qwen2.5-Coder-7B,
  Qwen3-4B-Instruct-2507, Qwen3-8B (thinking off), plus a **bluffer**: Qwen2.5-7B instructed to always state
  confidence of 0.95 or higher. Six agents.
- **Replication panel** (`panels/mixed_families.json`): Qwen3-8B, Ministral-3-8B, Llama-3.1-Nemotron-Nano-8B,
  Gemma-3-4B, Phi-4-mini.
- **Questions:** 600 MATH level 4-5 problems (`logs/math_extra.jsonl`, `--level 4,5`, fixed shuffle).
- **Settings:** warm-up 50, at most 3 rounds, temperature 0.7, two random seatings per contested question,
  rationale up to about 200 words, max 1500 output tokens. Prestige shown to agents only in `prestige` and
  `calib` (`--show-reliability policy`).
- **Policies** (all but `all_speak` use one advocate per distinct answer, the most trusted shown last):

| Policy | Signal that picks advocates, orders them and weights the vote |
|---|---|
| `all_speak` | none: everyone speaks, unweighted majority (baseline) |
| `prestige` | running round-1 accuracy before the question |
| `confidence` | stated confidence |
| `calib` | the agent's past accuracy at the confidence level it states now (5 bins, shrunk toward its prestige) |

  Vote weight = max(0, log(s (k-1) / (1-s))), s = the signal, k = number of distinct round-1 answers;
  all-zero weights fall back to one agent one vote. One agent one vote during the warm-up (prestige, calib).

## Pilot (health check only, not a test)
Round 1 on the first 100 questions. The main run goes ahead unless replies fail to parse for more than 20% of
calls after retries or an agent's accuracy is 0%. Pilot answers are not used in any test.

## Analysis set
Contested questions (agents disagree after round 1) after the warm-up, on which every policy completed.
Accuracy per question is averaged over the two seatings.

## Primary test (one)
**Main panel: `prestige` beats `all_speak`.** Confirmed if the lower end of the one-sided 95% paired bootstrap
interval (equivalently, the two-sided 90% interval) for accuracy(prestige) - accuracy(all_speak) is above 0.

## Secondary tests (main panel; Holm-corrected as a family of four, two-sided unless stated)
1. `confidence` vs `all_speak`.
2. `calib` vs `all_speak`.
3. `prestige` vs `confidence`, one-sided, predicted prestige higher: confidence should over-trust the bluffer.
4. `calib` vs `prestige`, two-sided: does reading confidence through the track record add anything?

## Reported, not tested
- Each policy vs the top-prestige agent's round-1 answer (does any policy beat the best agent?).
- Who speaks vs how votes count: every debate format re-scored under majority, prestige, confidence, calib and
  follow-the-top-agent votes, with the structure effect (format minus `all_speak` at the same vote) and its CI.
- How often each agent, the bluffer in particular, is the last (most trusted) advocate under each policy.
  Prediction: the bluffer is last most often under `confidence`, rarely under `prestige`.
- Position effect: switching to the answer argued last vs first, split by correctness.
- D = confidence - prestige over time (50-question moving window). Prediction: flat after the warm-up.
- The replication panel with the same tests. Prediction: smaller prestige effect, since no agent was clearly
  more reliable there in the earlier run.

## Not changed after seeing results
Nothing above is added, dropped or rerun after seeing results, except automatic retries of failed calls and
resuming interrupted jobs.

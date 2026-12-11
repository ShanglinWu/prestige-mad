# Pre-registration addendum: error independence x skill spread (v4 2 x 2)

Written 2026-12-11, before any of these runs. Commit before the first main run. Same code, settings, question set
and analysis set as PREREG_v4.md (prestige_mad_v4.py, 600 MATH level 4-5 problems, warm-up 50, at most 3 rounds,
two seatings, policies all_speak, prestige, confidence, calib, none).

## Why
Across four earlier panels, debate's gain over the best agent tracked how independently agents failed, and
prestige's gain over standard debate tracked how unequal their skill was (analysis/diversity_check.py, exploratory,
with task confounded with panel). This design varies the two on one task.

## Cells (five agents each)

| | Similar skill | Unequal skill |
|---|---|---|
| **Correlated errors** | `clones`: five copies of Qwen3-4B-Instruct-2507 | `lead_copies`: Qwen3-4B-Instruct-2507 + four copies of Qwen2.5-7B-Instruct |
| **Independent errors** | `mixed`: Qwen3-8B, Ministral-3-8B, Nemotron-Nano-8B, Gemma-3-4B, Phi-4-mini | `lead_mixed`: Qwen3-4B-Instruct-2507, Ministral-3-8B, Nemotron-Nano-8B, Gemma-3-4B, Phi-4-mini |

Copies are separate agents calling the same model at temperature 0.7. The five-Qwen panel (`peers_bluffer`) is not
a cell: its measured error correlation in the earlier run (0.28) was close to the five families (0.24), so it does
not stand for correlated errors. It remains the test of prestige vs confidence in PREREG_v4.md.

## Manipulation checks (reported first)
- Mean pairwise error correlation of round-1 correctness is higher in each correlated cell than in the independent
  cell with the same skill level.
- Skill spread (best agent's round-1 accuracy minus the mean of the others) is higher in each unequal cell than in
  the similar cell with the same error level.
A failed check is reported as such, and the corresponding hypothesis is reported but not counted as a test.

## Hypotheses
Gains are measured on contested questions after the warm-up with every policy debated, two seatings averaged.
- **H1 (debate needs independent errors).** Debate gain = all_speak minus the top-prestige agent's round-1 answer.
  The mean over the independent row exceeds the mean over the correlated row. One-sided, bootstrap over each
  panel's questions separately; confirmed if the lower 5% bound is above 0.
- **H2 (trust needs inequality).** Prestige gain = prestige minus all_speak. The mean over the unequal column
  exceeds the mean over the similar column. Same test.
H1 and H2 are tested at 5% each (two pre-specified hypotheses, no correction).

## Reported, not tested
Every cell's gains for confidence and calib, the interaction of the two factors, the position effect, which agent
is trusted most under each policy, and D over time.

## Code
`scripts/slurm/panel_h100_v4.sbatch` stages `clones`, `lead_copies`, `mixed`, `lead_mixed`;
`scripts/run_prestige_v4.sh` with the same stage names; report with `analysis/twobytwo_report.py`.
Nothing is added, dropped or rerun after seeing results, apart from retries and resuming interrupted jobs.

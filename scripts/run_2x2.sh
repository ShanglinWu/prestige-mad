#!/usr/bin/env bash
# run_2x2.sh -- the whole error-independence x skill-spread experiment (PREREG_v4_2x2.md) from one script.
#
#   bash scripts/run_2x2.sh            # on the Slurm cluster: queue all four cells, each with automatic resumes
#                                      # (elsewhere: run the four cells one after another on local GPUs)
#   bash scripts/run_2x2.sh status     # how far each cell has got
#   bash scripts/run_2x2.sh report     # the 2x2 report, once all four cells are done
#
# Cells: clones (correlated, similar), lead_copies (correlated, unequal), mixed (independent, similar),
# lead_mixed (independent, unequal). Each Slurm job is under an hour, so every cell is queued as a chain of
# RESUBMITS jobs; each job resumes the same store and a finished cell's later jobs end in seconds.
set -euo pipefail
cd "$(dirname "$0")/.."
CMD=${1:-run}
CELLS=(clones lead_copies mixed lead_mixed)
RESUBMITS=${RESUBMITS:-8}
store() { echo "runs/v4_${1}_math45_n600.jsonl"; }

case "$CMD" in
  run)
    if command -v sbatch >/dev/null; then
      for c in "${CELLS[@]}"; do
        prev=$(sbatch --parsable --job-name="v4-$c" --export=ALL,STAGE=$c scripts/slurm/panel_h100_v4.sbatch)
        ids=$prev
        for _ in $(seq 2 "$RESUBMITS"); do
          prev=$(sbatch --parsable --dependency=afterany:$prev --job-name="v4-$c" \
                 --export=ALL,STAGE=$c,SKIP_PILOT=1 scripts/slurm/panel_h100_v4.sbatch)
          ids="$ids $prev"
        done
        echo "$c: jobs $ids"
      done
      echo "queued. Check progress with: bash scripts/run_2x2.sh status"
    else
      for c in "${CELLS[@]}"; do
        bash scripts/run_prestige_v4.sh "$c"
        pkill -f 'vllm serve' || true; sleep 10
      done
      bash "$0" report
    fi ;;
  status)
    for c in "${CELLS[@]}"; do
      s=$(store "$c")
      if [[ -f "$s" ]]; then
        python3 - "$s" "$c" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
r0 = [r for r in rows if r["kind"] == "r0"]
ids = next(r["cfg"]["agents"] for r in rows if r["kind"] == "config")
pols = [p for p in next(r["cfg"]["policies"] for r in rows if r["kind"] == "config").split(",") if p != "none"]
cont = sum(len({t["answer"] for t in r["turns"].values()}) > 1 for r in r0)
deb = sum(r["kind"] == "debate" for r in rows)
print(f"{sys.argv[2]:12s} round 1: {len(r0)}/600   debates: {deb}/~{cont * len(pols)}")
PY
      else
        printf "%-12s not started\n" "$c"
      fi
    done ;;
  report)
    python3 analysis/twobytwo_report.py --clones "$(store clones)" --lead-copies "$(store lead_copies)" \
      --mixed "$(store mixed)" --lead-mixed "$(store lead_mixed)" ;;
  *)
    echo "usage: bash scripts/run_2x2.sh [run|status|report]"; exit 1 ;;
esac

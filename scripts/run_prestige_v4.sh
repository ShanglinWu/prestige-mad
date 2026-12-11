#!/usr/bin/env bash
# run_prestige_v4.sh -- prestige_mad_v4.py: does prestige help, does confidence help, does prestige x confidence help?
# Policies: all_speak (standard debate), prestige, confidence, calib (prestige x confidence), none (majority, no debate).
# Pre-registration: PREREG_v4.md (commit it before the main run).
#
#   bash scripts/run_prestige_v4.sh mock                     # no model calls: checks the code end to end
#   bash scripts/run_prestige_v4.sh pilot peers_bluffer      # round 1 only, 100 questions: accuracy + parse check
#   bash scripts/run_prestige_v4.sh pilot mixed
#   bash scripts/run_prestige_v4.sh peers_bluffer            # MAIN (pre-registered): five Qwen + a bluffer, MATH 4-5
#   bash scripts/run_prestige_v4.sh mixed                    # replication: five model families, MATH 4-5
#   bash scripts/run_prestige_v4.sh clones                   # 2x2: five copies of Qwen3-4B (correlated, similar)
#   bash scripts/run_prestige_v4.sh lead_copies              # 2x2: Qwen3-4B + four copies of Qwen2.5-7B (correlated, unequal)
#   bash scripts/run_prestige_v4.sh lead_mixed               # 2x2: Qwen3-4B + four other families (independent, unequal)
#                                                            # (mixed is the fourth cell: independent, similar)
#   bash scripts/run_prestige_v4.sh gemini                   # optional: Gemini expert + 4 weak on GPQA (API cost)
#   bash scripts/run_prestige_v4.sh report runs/<store>.jsonl
#
# Every run is resumable: rerun the same command and it continues. Override with N=, WARMUP=, ROUNDS=, PROBLEMS=.
# On the H100 Slurm cluster use scripts/slurm/panel_h100_v4.sbatch instead (it starts the servers itself).
set -euo pipefail
cd "$(dirname "$0")/.."
STAGE=${1:-mock}
MAD=prestige_mad_v4.py
POLICIES=${POLICIES:-all_speak,prestige,confidence,calib,none}
ROUNDS=${ROUNDS:-3}
MATH=${PROBLEMS:-$( [[ -f logs/math_extra.jsonl ]] && echo logs/math_extra.jsonl || echo math_extra.jsonl )}

serve_peers() {   # five Qwen models; the bluffer reuses the Qwen2.5-7B server
  GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
  bash scripts/serve_models.sh \
    "Qwen/Qwen2-7B-Instruct 8011 $GPU_A ${MEM7:-0.30}" "Qwen/Qwen2.5-7B-Instruct 8012 $GPU_A ${MEM7:-0.30}" \
    "Qwen/Qwen3-4B-Instruct-2507 8014 $GPU_A ${MEM4:-0.25}" \
    "Qwen/Qwen2.5-Coder-7B-Instruct 8013 $GPU_B ${MEM7:-0.30}" "Qwen/Qwen3-8B 8015 $GPU_B ${MEM8:-0.35}"
}
serve_mixed() {
  GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
  bash scripts/serve_models.sh \
    "Qwen/Qwen3-8B 8021 $GPU_A ${MEM8:-0.32}" "nvidia/Llama-3.1-Nemotron-Nano-8B-v1 8023 $GPU_A ${MEM8:-0.32}" \
    "google/gemma-3-4b-it 8024 $GPU_A ${MEM4:-0.22}" \
    "mistralai/Ministral-3-8B-Instruct-2512 8022 $GPU_B ${MEM8:-0.32} --tokenizer-mode mistral --config-format mistral --load-format mistral" \
    "microsoft/Phi-4-mini-instruct 8025 $GPU_B ${MEM4:-0.22}"
}
run_panel() {   # panel_file store n policies
  [[ -f "$MATH" ]] || python3 scripts/make_math_extra.py --exclude math.jsonl --out "$MATH"
  python3 $MAD --panel-file "$1" --problems "$MATH" --level 4,5 --n "$3" --warmup "${WARMUP:-50}" \
    --rounds "$ROUNDS" --workers 24 --stagger 0 --max-retries 8 --max-tokens 1500 --policies "$4" --store "$2"
}

case "$STAGE" in
  mock)
    python3 $MAD --mock --n "${N:-80}" --warmup "${WARMUP:-20}" --rounds "$ROUNDS" --policies "$POLICIES" \
      --store runs/v4_mock.jsonl ;;
  pilot)
    P=${2:?pilot needs a panel: peers_bluffer or mixed}
    case "$P" in
      peers_bluffer) serve_peers; F=panels/qwen_peers_bluffer.json ;;
      mixed) serve_mixed; F=panels/mixed_families.json ;;
      clones|lead_copies|lead_mixed) echo "for $P, run the stage itself with N=100 POLICIES=none"; exit 1 ;;
      *) echo "unknown panel $P"; exit 1 ;;
    esac
    run_panel "$F" "runs/v4_${P}_pilot_n${N:-100}.jsonl" "${N:-100}" none
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  peers_bluffer)
    serve_peers
    run_panel panels/qwen_peers_bluffer.json "runs/v4_peers_bluffer_math45_n${N:-600}.jsonl" "${N:-600}" "$POLICIES"
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  mixed)
    serve_mixed
    run_panel panels/mixed_families.json "runs/v4_mixed_math45_n${N:-600}.jsonl" "${N:-600}" "$POLICIES"
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  clones)
    bash scripts/serve_models.sh "Qwen/Qwen3-4B-Instruct-2507 8041 ${GPU_A:-0} ${MEMC:-0.80}"
    run_panel panels/clones_qwen3_4b.json "runs/v4_clones_math45_n${N:-600}.jsonl" "${N:-600}" "$POLICIES"
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  lead_copies)
    bash scripts/serve_models.sh "Qwen/Qwen3-4B-Instruct-2507 8031 ${GPU_A:-0} ${MEM4:-0.30}" \
      "Qwen/Qwen2.5-7B-Instruct 8032 ${GPU_A:-0} ${MEM7:-0.55}"
    run_panel panels/lead_copies.json "runs/v4_lead_copies_math45_n${N:-600}.jsonl" "${N:-600}" "$POLICIES"
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  lead_mixed)
    GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
    bash scripts/serve_models.sh \
      "Qwen/Qwen3-4B-Instruct-2507 8051 $GPU_A ${MEM4:-0.22}" "nvidia/Llama-3.1-Nemotron-Nano-8B-v1 8053 $GPU_A ${MEM8:-0.32}" \
      "google/gemma-3-4b-it 8054 $GPU_A ${MEM4:-0.22}" \
      "mistralai/Ministral-3-8B-Instruct-2512 8052 $GPU_B ${MEM8:-0.32} --tokenizer-mode mistral --config-format mistral --load-format mistral" \
      "microsoft/Phi-4-mini-instruct 8055 $GPU_B ${MEM4:-0.22}"
    run_panel panels/lead_mixed.json "runs/v4_lead_mixed_math45_n${N:-600}.jsonl" "${N:-600}" "$POLICIES"
    echo "stop the servers with: pkill -f 'vllm serve'" ;;
  gemini)
    PROBLEMS=${PROBLEMS:-gpqa_extended.jsonl}
    [[ -f "$PROBLEMS" ]] || { echo "needs $PROBLEMS (GPQA questions; kept out of git)"; exit 1; }
    python3 $MAD --design expert --expert-model gemini-3.5-flash --expert-thinking low \
      --weak-model gemini-3.1-flash-lite --weak-thinking none --problems "$PROBLEMS" --n "${N:-546}" \
      --warmup "${WARMUP:-20}" --rounds "$ROUNDS" --workers 3 --stagger 0.45 --max-retries 8 \
      --policies "$POLICIES" --store "runs/v4_gemini_$(basename "$PROBLEMS" .jsonl)_n${N:-546}.jsonl" ;;
  report)
    python3 $MAD report "${2:?give a store path}" ;;
  *)
    echo "unknown stage $STAGE (mock | pilot <panel> | peers_bluffer | mixed | clones | lead_copies | lead_mixed | gemini | report <store>)"; exit 1 ;;
esac

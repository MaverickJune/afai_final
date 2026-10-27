#!/bin/bash
#SBATCH --job-name=probe_rollout_length
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 1:00:00
#SBATCH --output=logs/%x_%j.out
# Response lengths of the SFT final model on the GRPO prompts, sampled like the GRPO rollouts (jobs/lib/eval/
# rollout_length_probe.py): share cut off at 8192 vs 16384 tokens, and whether it writes on after <|im_end|> when only
# <|endoftext|> stops generation. Result -> experiments/sft_grpo_openr1math_idx3k0/rollout_length_probe.json
# usage: sbatch jobs/probe_rollout_length.sbatch [MODEL_DIR] [N] [N_STOP_CHECK]   (default: SFT step 976, 384, 32)
#        SETTINGS="1.0:1.0 0.6:0.95" sbatch ...   temperature:top-p pairs, one server (default "1.0:1.0", the rollout's).
#        Results: rollout_length_probe_t<T>_p<P>.json (first run, job 30923747: rollout_length_probe.json); samples on scratch.
set -euo pipefail
source jobs/slime_common.sh
source jobs/configs/sft_grpo_openr1_idx3k0.sh
MODEL_DIR=${1:-$INIT_HF}; N=${2:-384}; NSC=${3:-32}; SETTINGS=${SETTINGS:-1.0:1.0}
BASE_HF=$SCR/models/Qwen3-30B-A3B-Base
OUT_DIR=$SCR/eval/rollout_length_probe
RESULT=experiments/sft_grpo_openr1math_idx3k0/rollout_length_probe.json
mkdir -p "$OUT_DIR" "$(dirname "$RESULT")"
echo "host: $(hostname)  start: $(date)  job: $SLURM_JOB_ID  model: $MODEL_DIR  data: $GRPO_DATA"
[ -f "$GRPO_DATA" ] || { echo "missing $GRPO_DATA (jobs/prep_openr1_grpo.sbatch)"; exit 1; }

PORT=$((30000 + SLURM_JOB_ID % 1000))
# Same server setup as jobs/eval_bench.sbatch (tokenizer from the base model, weights from MODEL_DIR).
slime_exec python -m sglang.launch_server --model-path "$MODEL_DIR" --tokenizer-path "$BASE_HF" \
    --host 127.0.0.1 --port "$PORT" --tp-size 1 --mem-fraction-static 0.85 --random-seed 0 \
    > "$OUT_DIR/sglang_server_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then echo "server healthy after $((i*5))s"; break; fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then echo "server died"; tail -50 "$OUT_DIR/sglang_server_${SLURM_JOB_ID}.log"; exit 1; fi
    sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after 20 min"; exit 1; }

for st in $SETTINGS; do
    T=${st%%:*}; TP=${st##*:}
    R=${RESULT%.json}_t${T}_p${TP}.json
    slime_exec python jobs/lib/eval/rollout_length_probe.py --server "http://127.0.0.1:$PORT" --tokenizer "$BASE_HF" \
        --data "$GRPO_DATA" --n "$N" --n-stop-check "$NSC" --temperature "$T" --top-p "$TP" --out "$R" \
        --samples "$OUT_DIR/samples_t${T}_p${TP}_${SLURM_JOB_ID}.jsonl"
done
echo "end: $(date)"

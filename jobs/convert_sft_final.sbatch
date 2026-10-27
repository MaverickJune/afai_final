#!/bin/bash
#SBATCH --job-name=convert_sft_final
#SBATCH --partition=gpu_h200
#SBATCH --gpus=h200:1
#SBATCH -c 8
#SBATCH --mem=256G
#SBATCH -t 3:00:00
#SBATCH --output=logs/%x_%j.out
# Initial weights of the SFT -> GRPO run (jobs/configs/sft_grpo_openr1_idx3k0.sh):
#   1) SFT final weights-only HF export (step 976) -> Megatron torch_dist ($INIT_TORCH_DIST; --ref-load, and the
#      actor's initial weights while the run has no checkpoint of its own)
#   2) torch_dist -> HF round trip (node-local /tmp, removed at exit): every tensor bit-identical to the SFT export
#   3) dry run of the real 8-GPU GRPO argument list (full slime/Megatron validation, incl. the model args against the
#      checkpoint's config.json; needs a GPU) -> experiments/sft_grpo_openr1math_idx3k0/resolved_args.json
# Same conversion as jobs/convert_30b.sbatch (base model). Run after jobs/prep_openr1_grpo.sbatch (data).
set -euo pipefail
source jobs/slime_common.sh
source jobs/configs/sft_grpo_openr1_idx3k0.sh
echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

HF=$INIT_HF
OUT=$INIT_TORCH_DIST
RT=/tmp/sft_final_hf_roundtrip_$SLURM_JOB_ID
trap 'rm -rf "$RT"' EXIT
[ -f "$HF/config.json" ] || { echo "missing SFT final checkpoint $HF"; exit 1; }
rm -rf "$OUT"   # output of a previous run of this job only
mkdir -p "$(dirname "$OUT")"
df -h /tmp

slime_exec bash -c "
set -euo pipefail
source /root/slime/scripts/models/qwen3-30B-A3B.sh
cd /root/slime
echo '=== [1] HF -> torch_dist'
python tools/convert_hf_to_torch_dist.py \${MODEL_ARGS[@]} --hf-checkpoint $HF --save $OUT
ls -la $OUT $OUT/release
echo '=== [2] torch_dist -> HF (round trip) + compare'
python $PWD/jobs/lib/convert_torch_dist_to_hf.py --input-dir $OUT/release \
    --output-dir $RT --origin-hf-dir $HF --vocab-size 151936
python $PWD/jobs/lib/compare_hf.py $HF $RT
"
du -sh "$OUT"

echo "=== [3] DRY_RUN of the real 30B GRPO launch arguments"
mkdir -p experiments/sft_grpo_openr1math_idx3k0
slime_exec env "${GRPO_ENV[@]}" NGPUS=8 DRY_RUN=1 \
    DRY_RUN_ARGS_JSON="$PWD/experiments/sft_grpo_openr1math_idx3k0/resolved_args.json" \
    bash jobs/lib/run_30b.sh grpo "$GRPO_RUN" "${GRPO_ARGS[@]}"
slime_exec python3 - "$PWD/experiments/sft_grpo_openr1math_idx3k0/resolved_args.json" "$INIT_HF" "$INIT_TORCH_DIST" "$GRPO_DATA" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))
want = {"hf_checkpoint": sys.argv[2], "ref_load": sys.argv[3], "prompt_data": sys.argv[4],
        "rollout_stop_token_ids": [151643, 151645], "rm_type": "math"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
print("resolved:", {k: a.get(k) for k in list(want) + ["rollout_max_response_len", "lr", "n_samples_per_prompt",
                                                       "rollout_batch_size", "global_batch_size", "num_epoch"]})
sys.exit(f"FAIL: {bad}" if bad else 0)
EOF
# The dry run's train_args_*.txt is the only thing it leaves in the (otherwise empty) run dir.
echo "CONVERT + DRY RUN: PASS"
echo "end: $(date)"

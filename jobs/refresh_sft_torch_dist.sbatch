#!/bin/bash
#SBATCH --job-name=refresh_sft_torch_dist
#SBATCH --partition=gpu_devel
#SBATCH --gpus=h200:1
#SBATCH -c 8
#SBATCH --mem=256G
#SBATCH -t 0:30:00
#SBATCH --output=logs/%x_%j.out
# Rebuild the SFT -> GRPO run's --ref-load (SFT step 976 as Megatron torch_dist) into a NEW scratch directory, so the
# queued resume jobs have one that is not near the 30-day scratch purge (the original is from Oct 27). Same steps as
# jobs/convert_sft_final.sbatch (7 min there), but:
#   - reads the SFT weights from the project backup ($INIT_HF), writes $OUT; never touches $INIT_TORCH_DIST or $GRPO_RUN
#   - the dry run uses a throwaway run dir in /tmp and the new paths (OUT, home copy of the prompt data)
# The config (jobs/configs/sft_grpo_openr1_idx3k0.sh) is switched to $OUT by hand after this job prints PASS.
set -euo pipefail
source jobs/slime_common.sh
source jobs/configs/sft_grpo_openr1_idx3k0.sh
echo "host: $(hostname)  start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

HF=$INIT_HF
OUT=${OUT:-$SCR/ckpt/${SFT_NAME}_step00976_torch_dist_r2}
DATA=${DATA:-$PWD/data/openr1_math_grpo/$(basename "$GRPO_DATA")}
RT=/tmp/sft_final_hf_roundtrip_$SLURM_JOB_ID
DRY_RUN_DIR=/tmp/sft_grpo_dryrun_$SLURM_JOB_ID
trap 'rm -rf "$RT" "$DRY_RUN_DIR"' EXIT
[ -f "$HF/config.json" ] || { echo "missing SFT final checkpoint $HF"; exit 1; }
[ -f "$DATA" ] || { echo "missing prompt data $DATA"; exit 1; }
[ "$OUT" != "$INIT_TORCH_DIST" ] || { echo "OUT must differ from the config's current INIT_TORCH_DIST"; exit 1; }
rm -rf "$OUT"   # output of a previous run of this job only
mkdir -p "$(dirname "$OUT")" "$DRY_RUN_DIR"
echo "HF: $HF"; echo "OUT: $OUT"; echo "DATA: $DATA"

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

echo "=== [3] DRY_RUN of the real 30B GRPO launch arguments with the new paths"
# Later assignments win in env(1): REF_LOAD / PROMPT_DATA override the config's values.
slime_exec env "${GRPO_ENV[@]}" REF_LOAD="$OUT" PROMPT_DATA="$DATA" NGPUS=8 DRY_RUN=1 \
    DRY_RUN_ARGS_JSON="$DRY_RUN_DIR/resolved_args.json" \
    bash jobs/lib/run_30b.sh grpo "$DRY_RUN_DIR/run" "${GRPO_ARGS[@]}"
slime_exec python3 - "$DRY_RUN_DIR/resolved_args.json" "$INIT_HF" "$OUT" "$DATA" <<'EOF'
import json, sys
a = json.load(open(sys.argv[1]))
want = {"hf_checkpoint": sys.argv[2], "ref_load": sys.argv[3], "prompt_data": sys.argv[4],
        "rollout_stop_token_ids": [151643, 151645], "rm_type": "math"}
bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
print("resolved:", {k: a.get(k) for k in list(want) + ["rollout_max_response_len", "lr", "n_samples_per_prompt",
                                                       "rollout_batch_size", "global_batch_size", "num_epoch"]})
sys.exit(f"FAIL: {bad}" if bad else 0)
EOF
echo "REFRESH + DRY RUN: PASS"
echo "end: $(date)"

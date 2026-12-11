#!/bin/bash
#SBATCH --job-name=grpo_openr1_30b
#SBATCH --partition=gpu_h200,gpu_b200
#SBATCH --gpus=8
#SBATCH -N 1
#SBATCH -c 48
#SBATCH --mem=1000G
#SBATCH -t 48:00:00
#SBATCH --output=logs/%x_%j.out
# Qwen3-30B-A3B-Base GRPO, OpenR1-Math rows 0,3,6,.. (31,245 prompts), 1 epoch, router trained
# (dataset: open-r1/OpenR1-Math-220k default/train, pandas iloc[0::3]; disjoint from the SFT run's iloc[1::3]).
# Settings: jobs/configs/grpo_openr1_idx3k0.sh, documented in experiments/grpo_openr1math_idx3k0/SETTINGS.md.
# Checkpoints (jobs/lib/sft_ckpt.py), under $GRPO_RUN:
#   hf_ckpts/step_NNNNN/  10 weights-only bf16 HF checkpoints at log-spaced steps of the whole run
#   ckpt/iter_NNNNNNN/    ONE full resumable Megatron checkpoint (near the job time limit, or at the end)
# Resume: submit this same script again (it continues from ckpt/). STATUS says "done" or "needs_resume ...".
# usage: sbatch jobs/grpo_openr1_30b.sbatch [CONFIG]   (default jobs/configs/grpo_openr1_idx3k0.sh, GRPO first;
#        jobs/configs/sft_grpo_openr1_idx3k0.sh: SFT -> GRPO, from the SFT final checkpoint)
# Extension beyond the finished 976 steps (GRPO first only; same recipe, continues its step-976 checkpoint in
# $SCR/runs/<name>_ext):
#   sbatch jobs/restore_grpo_ext.sbatch <copy of $SCR>            once (CPU): inputs + checkpoint onto scratch
#   GRPO_TOTAL_STEPS=1952 sbatch jobs/grpo_openr1_30b.sbatch      resubmit the same command after a time-limit stop;
#                                                                 later GRPO_TOTAL_STEPS=2928 continues the same dir
set -euo pipefail
source jobs/slime_common.sh
GRPO_CONFIG=${1:-jobs/configs/grpo_openr1_idx3k0.sh}
source "$GRPO_CONFIG"
GRPO_TOTAL_STEPS=${GRPO_TOTAL_STEPS:-976}
echo "host: $(hostname)  start: $(date)  job: $SLURM_JOB_ID  config: $GRPO_CONFIG  total steps: $GRPO_TOTAL_STEPS  run: $GRPO_RUN"
[ -f "$GRPO_DATA" ] || { echo "missing prompt data $GRPO_DATA (jobs/prep_openr1_grpo.sbatch)"; exit 1; }
for kv in "${GRPO_ENV[@]}"; do   # initial weights, when the config sets them (default: the base model)
    if [[ $kv == HF_CKPT=* || $kv == REF_LOAD=* ]]; then
        [ -d "${kv#*=}" ] || { echo "missing initial weights: $kv"; exit 1; }
        echo "initial weights: $kv"
    fi
done
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p "$GRPO_RUN"
if [ -f "$GRPO_RUN/STATUS" ] && grep -q "^done ($GRPO_TOTAL_STEPS steps)" "$GRPO_RUN/STATUS"; then
    echo "run already finished: $(cat "$GRPO_RUN/STATUS")"; exit 0
fi
if grep -q "^needs_resume" "$GRPO_RUN/STATUS" 2>/dev/null && [ ! -f "$GRPO_RUN/ckpt/latest_checkpointed_iteration.txt" ]; then
    echo "STATUS says resume but $GRPO_RUN/ckpt has no checkpoint (purged?); refusing to restart from scratch"; exit 1
fi
find "$GRPO_RUN/ckpt" -maxdepth 1 -type d -name 'iter_*' -empty -print -delete 2>/dev/null   # left by a killed save
if [ "$GRPO_TOTAL_STEPS" != 976 ]; then
    # Without a checkpoint in ckpt/, slime silently starts from the base model (--ref-load); a missing --ref-load
    # only warns in Megatron. So check the inputs here (jobs/restore_grpo_ext.sbatch restores them).
    for f in "$GRPO_RUN/ckpt/latest_checkpointed_iteration.txt" "$SCR/models/Qwen3-30B-A3B-Base/config.json" \
             "$SCR/ckpt/Qwen3-30B-A3B-Base_torch_dist/latest_checkpointed_iteration.txt"; do
        [ -f "$f" ] || { echo "extension: missing $f -- run jobs/restore_grpo_ext.sbatch first"; exit 1; }
    done
    [ "$(sha256sum < "$GRPO_DATA" | cut -d' ' -f1)" = "$GRPO_DATA_SHA256" ] \
        || { echo "extension: $GRPO_DATA is not the prepared prompt file (sha256); the data cursor needs it"; exit 1; }
    echo "extension: resuming iteration $(cat "$GRPO_RUN/ckpt/latest_checkpointed_iteration.txt") of $GRPO_RUN/ckpt"
fi
JOB_END_EPOCH=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)}
echo "job ends at $(date -d @"$JOB_END_EPOCH")"
{
    echo "job $SLURM_JOB_ID ($GRPO_CONFIG) on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) x8"
    echo "  start $(date)  end limit $(date -d @"$JOB_END_EPOCH")  repo $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
} >> "$GRPO_RUN/jobs.log"

# SFT_STOP_AFTER_STEP=N (sbatch --export=ALL,SFT_STOP_AFTER_STEP=N): stop after step N with a full checkpoint
# (SFT_STOP_SAVE=hf: weights-only HF checkpoint instead, e.g. to extend a run by a few steps for analysis).
slime_exec env "${GRPO_ENV[@]}" JOB_END_EPOCH="$JOB_END_EPOCH" RAY_CPUS="$SLURM_CPUS_PER_TASK" \
    ${SFT_STOP_AFTER_STEP:+SFT_STOP_AFTER_STEP="$SFT_STOP_AFTER_STEP"} ${SFT_STOP_SAVE:+SFT_STOP_SAVE="$SFT_STOP_SAVE"} \
    bash jobs/lib/run_30b.sh grpo "$GRPO_RUN" "${GRPO_ARGS[@]}"

echo "STATUS: $(cat "$GRPO_RUN/STATUS" 2>/dev/null || echo missing)"
ls "$GRPO_RUN/hf_ckpts" "$GRPO_RUN/ckpt" 2>&1
du -sh "$GRPO_RUN"/hf_ckpts "$GRPO_RUN"/ckpt 2>/dev/null || true
echo "end: $(date)"

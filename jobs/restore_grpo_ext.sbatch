#!/bin/bash
#SBATCH --job-name=restore_grpo_ext
#SBATCH --partition=day
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 12:00:00
#SBATCH --output=logs/%x_%j.out
# CPU only. Run once before the GRPO extension (GRPO_TOTAL_STEPS > 976, jobs/configs/grpo_openr1_idx3k0.sh):
#   [1] restores on scratch what the run reads and the 30-day scratch purge removed or left incomplete: base model
#       (HF + torch_dist), GRPO prompts, the tiny test model. Source: SRC_ROOT, a copy of $SCR
#   [2] seeds the extension run dir $GRPO_EXT_RUN with the finished run's full checkpoint (step 976: weights,
#       optimizer, scheduler, RNG, data cursor), so the extension continues it exactly
#   [3] links the finished run's HF checkpoints (steps 1..976) into $GRPO_EXT_RUN/hf_ckpts/, so analyses of the
#       extension see one trajectory from step 1
# usage: sbatch jobs/restore_grpo_ext.sbatch SRC_ROOT [SRC_RUN]
#   SRC_ROOT  copy of $SCR with models/ ckpt/ data/ runs/ (e.g. /nfs/roberts/project/pi_bk469/ss2884/af_final);
#             "-" skips [1]
#   SRC_RUN   the finished run to continue (default SRC_ROOT/runs/<GRPO_NAME>)
# Sources are only read. Copies use plain `cp -r` (new timestamps: the next scratch purge does not see them as old).
# A destination counts as complete when it has every source file with the same size; complete ones are skipped.
# [2] never touches $GRPO_EXT_RUN/ckpt once it holds a checkpoint. latest_checkpointed_iteration.txt is copied last,
# so an interrupted copy can simply be rerun.
set -euo pipefail
source jobs/slime_common.sh
source jobs/configs/grpo_openr1_idx3k0.sh
SRC_ROOT=${1:?usage: sbatch jobs/restore_grpo_ext.sbatch SRC_ROOT [SRC_RUN]}
SRC_RUN=${2:-$SRC_ROOT/runs/$GRPO_NAME}
DEST=$GRPO_EXT_RUN
echo "host: $(hostname)  start: $(date)  job: ${SLURM_JOB_ID:-none}"
echo "SRC_ROOT=$SRC_ROOT  SRC_RUN=$SRC_RUN  ->  DEST=$DEST  (SCR=$SCR)"

listing() { [ -d "$1" ] && (cd "$1" && find . -type f -printf '%P %s\n' | sort) || true; }   # "path size" per file
n_missing() { comm -23 <(listing "$1") <(listing "$2") | wc -l; }   # source files absent or of another size in $2
sync_dir() {
    local src=$1 dst=$2 n total
    [ -d "$src" ] || { echo "FAIL: missing $src"; exit 1; }
    total=$(listing "$src" | wc -l)
    [ "$total" -gt 0 ] || { echo "FAIL: no files found in $src"; exit 1; }   # never call an empty listing complete
    n=$(n_missing "$src" "$dst")
    if [ "$n" -eq 0 ]; then echo "  complete: $dst"; return; fi
    echo "  copying $(du -sh "$src" | cut -f1): $src -> $dst ($((n)) of $((total)) files missing or different)"
    mkdir -p "$dst"
    cp -r "$src/." "$dst/"
    n=$(n_missing "$src" "$dst")
    [ "$n" -eq 0 ] || { echo "FAIL: $((n)) files still differ in $dst"; exit 1; }
    echo "  done: $dst"
}

if [ "$SRC_ROOT" != - ]; then
    echo "=== [1] inputs of the run on scratch"
    for rel in models/Qwen3-30B-A3B-Base ckpt/Qwen3-30B-A3B-Base_torch_dist data/openr1_math_grpo; do
        sync_dir "$SRC_ROOT/$rel" "$SCR/$rel"
    done
    # tiny random MoE (from verify_router_freeze.sbatch), only for jobs/test_grpo_ckpt_tiny.sbatch
    if [ -d "$SRC_ROOT/verify/router_freeze" ]; then
        sync_dir "$SRC_ROOT/verify/router_freeze" "$SCR/verify/router_freeze"
    else
        echo "  note: no $SRC_ROOT/verify/router_freeze; test_grpo_ckpt_tiny needs it (run verify_router_freeze.sbatch)"
    fi
fi
got=$(sha256sum "$GRPO_DATA" | cut -d' ' -f1)
[ "$got" = "$GRPO_DATA_SHA256" ] \
    || { echo "FAIL: $GRPO_DATA sha256 $got, expected $GRPO_DATA_SHA256 (the data cursor needs this exact file)"; exit 1; }
echo "  prompts: sha256 ok"

echo "=== [2] full checkpoint of $SRC_RUN -> $DEST/ckpt"
N=$(cat "$SRC_RUN/ckpt/latest_checkpointed_iteration.txt")
[[ $N =~ ^[0-9]+$ ]] || { echo "FAIL: $SRC_RUN/ckpt/latest_checkpointed_iteration.txt = '$N', not an iteration"; exit 1; }
ITER=$(printf 'iter_%07d' "$N")
STATE=rollout/global_dataset_state_dict_$N.pt
for p in "$ITER" "$STATE"; do [ -e "$SRC_RUN/ckpt/$p" ] || { echo "FAIL: missing $SRC_RUN/ckpt/$p"; exit 1; }; done
if [ -f "$DEST/ckpt/latest_checkpointed_iteration.txt" ]; then
    echo "  $DEST/ckpt already holds iteration $(cat "$DEST/ckpt/latest_checkpointed_iteration.txt"): the extension" \
         "was seeded or has started; left unchanged"
else
    sync_dir "$SRC_RUN/ckpt/$ITER" "$DEST/ckpt/$ITER"
    mkdir -p "$DEST/ckpt/rollout"
    cp "$SRC_RUN/ckpt/$STATE" "$DEST/ckpt/$STATE"
    cmp "$SRC_RUN/ckpt/$STATE" "$DEST/ckpt/$STATE"
    cp "$SRC_RUN/ckpt/latest_checkpointed_iteration.txt" "$DEST/ckpt/"   # last: marks the checkpoint complete
    echo "seeded from $SRC_RUN/ckpt/$ITER on $(date) (job ${SLURM_JOB_ID:-none})" >> "$DEST/jobs.log"
    echo "  done: iteration $N (= step $((N + 1)))"
fi

echo "=== [3] HF checkpoints of $SRC_RUN linked into $DEST/hf_ckpts"
mkdir -p "$DEST/hf_ckpts"
for d in "$SRC_RUN"/hf_ckpts/step_*; do
    [ -d "$d" ] || continue
    l=$DEST/hf_ckpts/$(basename "$d")
    if [ -e "$l" ] && [ ! -L "$l" ]; then echo "  kept (written by the extension): $l"; else ln -sfn "$d" "$l"; fi
done
ls -l "$DEST/hf_ckpts"
du -sh "$DEST/ckpt"
echo "end: $(date)"

#!/bin/bash
#SBATCH --job-name=copy_sft_eval_outputs
#SBATCH --partition=day
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 2:00:00
#SBATCH --output=logs/%x_%j.out
# Copy the SFT-stage analysis outputs that exist only in scratch ($EVAL_ROOT, purged after 30 days) into home
# (backed up), so the report can be written without scratch. Copies only; the source is not touched.
#   bench/{base,sft_final}/    raw benchmark generations (*.samples.jsonl), summaries, SGLang logs
#   probe/sft/                 kl.csv, routing.csv, expert_load.csv.gz, per-checkpoint parts
#   param_diff/sft/            param_diff_modules.csv, param_diff_tensors.csv.gz (per tensor / per expert)
#   specialization_sft*.csv*   incl. the per-expert table that Figs. 6-7 are drawn from
#   run/                       top-level files of the SFT run dir (STATUS, ckpt_log.jsonl, jobs.log, resolved_args)
# Not copied: model weights (jobs/backup_sft_ckpts.sbatch), $SCR/data (inputs; jobs/prep_eval_bench.sbatch).
# Aborts before copying if the total exceeds MAX_GB. Every file is checked by sha256; sums in DEST/SHA256SUMS.
# Usage: sbatch jobs/copy_sft_eval_outputs.sbatch
set -euo pipefail
SCR=${SCR:-$HOME/scratch_pi_lz484/$USER}
source jobs/configs/eval.sh                             # EVAL_ROOT, SFT_RUN
DEST=${DEST:-$PWD/experiments/eval/raw/sft}             # gitignored
MAX_GB=${MAX_GB:-40}
echo "host: $(hostname)  start: $(date)  job: ${SLURM_JOB_ID:-none}"
echo "source: $EVAL_ROOT   dest: $DEST"

echo "--- everything in $EVAL_ROOT (for reference)"
du -h --max-depth=2 "$EVAL_ROOT" 2>/dev/null || true
ITEMS=()
for p in bench/base bench/sft_final probe/sft param_diff/sft specialization_sft.csv specialization_sft_experts.csv.gz; do
    if [ -e "$EVAL_ROOT/$p" ]; then ITEMS+=("$p"); else echo "missing (skipped): $EVAL_ROOT/$p"; fi
done
[ ${#ITEMS[@]} -gt 0 ] || { echo "nothing to copy"; exit 1; }
need=$(cd "$EVAL_ROOT" && du -scb "${ITEMS[@]}" | tail -1 | cut -f1)
echo "--- to copy: ${ITEMS[*]} + run metadata = $(( need / 1024**2 )) MiB (limit $MAX_GB GiB)"
[ $(( need / 1024**3 )) -lt "$MAX_GB" ] || { echo "larger than MAX_GB; not copying"; exit 1; }

mkdir -p "$DEST/run"
(cd "$EVAL_ROOT" && cp -a --parents "${ITEMS[@]}" "$DEST/")
find "$SFT_RUN" -maxdepth 1 -type f -exec cp -p {} "$DEST/run/" \;

# Verify against the source.
(cd "$EVAL_ROOT" && find "${ITEMS[@]}" -type f -print0 | xargs -0 -n 1 -P 4 sha256sum | sort -k2) > "$DEST/.src"
(cd "$SFT_RUN" && find . -maxdepth 1 -type f -printf '%P\0' | xargs -0 -n 1 sha256sum | sed 's|  |  run/|' | sort -k2) >> "$DEST/.src"
(cd "$DEST" && sha256sum -c --quiet .src) || { echo "VERIFY FAILED (resubmit to copy again)"; exit 1; }
mv "$DEST/.src" "$DEST/SHA256SUMS"
echo "verified: $(wc -l < "$DEST/SHA256SUMS") files identical"
du -sh "$DEST" "$DEST"/*
echo "end: $(date)"

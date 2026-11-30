#!/bin/bash
#SBATCH --job-name=backup_sft_ckpts
#SBATCH --partition=devel
#SBATCH -c 4
#SBATCH --mem=4G
#SBATCH -t 6:00:00
#SBATCH --output=logs/%x_%j.out
# devel starts within minutes (day estimated a 2.5-day wait for 8 CPU x 12 h, Oct 26); 6 h is devel's limit. Copy and
# verify are I/O-bound (eval outputs: 491 MiB copied + verified in 3 s), so ~569 GB should take ~1-2 h. If the job
# is cut off, resubmit: finished files are skipped. devel's per-user CPU cap blocks it while other devel jobs run.
# Back up the SFT weights used by the analysis from scratch (purged after 30 days) to the group project space.
# Copies only; never deletes or modifies the source. Safe to resubmit (files already copied are skipped).
#   copied:  hf_ckpts/step_*/  the 10 weights-only bf16 HF checkpoints (~57 GB each, ~569 GB total). Every one is
#                              read by eval_param_diff / eval_probe / eval_specialization (run_ckpts, jobs/configs/eval.sh)
#            run metadata      the top-level files of the run dir (STATUS, ckpt_log.jsonl, jobs.log, resolved_args_*)
#   skipped: ckpt/iter_*/      the full Megatron checkpoint (~399 GB: weights + optimizer state; only for resuming)
#            the base model and its torch_dist conversion (public; jobs/download_30b.sbatch, jobs/convert_30b.sbatch)
# Aborts before copying if the group project quota (getquota) lacks room for the copy plus MARGIN_GB.
# After copying, every file is checked by sha256 against the source; the sums are kept in DEST/SHA256SUMS.
# Usage: sbatch jobs/backup_sft_ckpts.sbatch          (DEST=<dir> sbatch ... to back up somewhere else)
set -euo pipefail
SCR=${SCR:-$HOME/scratch_pi_lz484/$USER}
source jobs/configs/eval.sh                             # SFT_RUN
DEST=${DEST:-$HOME/project_pi_lz484/$USER/backup/$(basename "$SFT_RUN")}
MARGIN_GB=${MARGIN_GB:-50}
NPROC=${SLURM_CPUS_PER_TASK:-4}
echo "host: $(hostname)  start: $(date)  job: ${SLURM_JOB_ID:-none}"
echo "source: $SFT_RUN"
echo "dest:   $DEST"

[ -f "$SFT_RUN/STATUS" ] && grep -q "^done" "$SFT_RUN/STATUS" || { echo "run is not finished (STATUS)"; exit 1; }
mapfile -t STEPS < <(cd "$SFT_RUN/hf_ckpts" && ls -d step_* | sort)
[ ${#STEPS[@]} -gt 0 ] || { echo "no checkpoints in $SFT_RUN/hf_ckpts"; exit 1; }
printf 'checkpoints (%d): %s\n' ${#STEPS[@]} "${STEPS[*]}"
mapfile -t META < <(find "$SFT_RUN" -maxdepth 1 -type f -printf '%f\n' | sort)

# Space: bytes still to copy vs. free group project quota (getquota data can be up to a day old, hence the margin).
need=$(( $(du -sb "$SFT_RUN/hf_ckpts" | cut -f1) - $( [ -d "$DEST/hf_ckpts" ] && du -sb "$DEST/hf_ckpts" | cut -f1 || echo 0) ))
free_gib=$(getquota 2>/dev/null | awk '$1 ~ /(^|:)project$/ && $2 == "GRP" {print $4 - $3; exit}') || true
[ -n "$free_gib" ] || { echo "could not read the project quota from getquota; not copying"; exit 1; }
echo "to copy: $(( need / 1024**3 )) GiB   project quota free: $free_gib GiB   margin: $MARGIN_GB GiB"
if [ $(( need / 1024**3 + MARGIN_GB )) -gt "${free_gib%.*}" ]; then
    echo "not enough project quota; not copying"; exit 1
fi

# Copy file by file (4 in parallel) via a .partial name, so an interrupted job never leaves a truncated file under
# the final name. Files already present with the same size and mtime are skipped (resubmit = resume).
copy_one() {
    local src=$SFT_RUN/$1 dst=$DEST/$1
    [ -f "$dst" ] && [ "$(stat -c '%s %Y' "$src")" = "$(stat -c '%s %Y' "$dst")" ] && return 0
    mkdir -p "$(dirname "$dst")" && cp -p "$src" "$dst.partial" && mv "$dst.partial" "$dst"
}
export -f copy_one; export SFT_RUN DEST
mkdir -p "$DEST"
find "$DEST" -name '*.partial' -type f -delete          # leftovers of an interrupted earlier job
t0=$(date +%s)
(cd "$SFT_RUN" && find hf_ckpts "${META[@]}" -type f -print0) | xargs -0 -P 4 -n 1 bash -c 'copy_one "$1"' _
echo "copied in $(( $(date +%s) - t0 )) s"

# Verify: every source file exists in the copy with the same sha256. A copy that differs is deleted (it would
# otherwise be skipped as "already copied" by a resubmit); files only in the copy are reported but kept.
sums() { (cd "$1" && find hf_ckpts "${META[@]}" -type f -print0 | xargs -0 -P "$NPROC" -n 1 sha256sum | sort -k2); }
sums "$SFT_RUN" > "$DEST/.sha256_source"
sums "$DEST" > "$DEST/.sha256_dest" || true            # a missing file shows up as "missing" below
awk 'NR == FNR {h[substr($0, 67)] = $1; next}
     {p = substr($0, 67); if (p in h) {if (h[p] != $1) print "differs " p; delete h[p]} else print "extra " p}
     END {for (p in h) print "missing " p}' "$DEST/.sha256_source" "$DEST/.sha256_dest" > "$DEST/.verify"
grep "^extra " "$DEST/.verify" || true
if grep -qE "^(differs|missing) " "$DEST/.verify"; then
    grep -E "^(differs|missing) " "$DEST/.verify" | head -20
    grep "^differs " "$DEST/.verify" | cut -d' ' -f2- | while IFS= read -r p; do rm -f -- "$DEST/$p"; done
    echo "VERIFY FAILED: removed the copies that differ; resubmit to copy them again"; exit 1
fi
mv "$DEST/.sha256_source" "$DEST/SHA256SUMS" && rm -f "$DEST/.sha256_dest" "$DEST/.verify"
echo "verified: $(wc -l < "$DEST/SHA256SUMS") files identical"

cat > "$DEST/BACKUP_INFO.txt" <<EOF
Backup of the SFT run's weights-only HF checkpoints (the files the analysis reads).
source:  $SFT_RUN
date:    $(date)   job ${SLURM_JOB_ID:-none}   repo $(git rev-parse --short HEAD 2>/dev/null || echo unknown)
copied:  hf_ckpts/{${STEPS[*]}} and ${META[*]}
skipped: ckpt/ (full Megatron checkpoint incl. optimizer state, resume-only)
check:   cd <this dir> && sha256sum -c SHA256SUMS
EOF
du -sh "$DEST"
echo "end: $(date)"

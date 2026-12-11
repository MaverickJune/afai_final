# Evaluation of the post-trained models (sourced by jobs/*eval*.sbatch after jobs/slime_common.sh, which sets SCR).
# Plan and analysis: experiments/eval/PLAN.md. Code: jobs/lib/eval/.

BASE_HF=$SCR/models/Qwen3-30B-A3B-Base
BENCH_DIR=$SCR/data/eval_bench                       # jobs/prep_eval_bench.sbatch (benchmarks + probes/)
EVAL_ROOT=$SCR/eval                                  # outputs (summaries are also copied to experiments/eval/results)
SFT_RUN=$SCR/runs/sft_openr1math_idx3k1_qwen3_30b_a3b_base
GRPO_RUN=$SCR/runs/grpo_openr1math_idx3k0_qwen3_30b_a3b_base
SFT_GRPO_RUN=$SCR/runs/sft_grpo_openr1math_idx3k0_qwen3_30b_a3b_base   # jobs/configs/sft_grpo_openr1_idx3k0.sh
# The SFT run's scratch copies were purged (30-day policy, Nov 16); its checkpoints live in the project backup
# (jobs/backup_sft_ckpts.sbatch, read-only in the container). Final SFT model = the SFT -> GRPO stage's reference.
SFT_BACKUP=/nfs/roberts/project/pi_lz484/$USER/sft_openr1math_idx3k1_qwen3_30b_a3b_base
SFT_FINAL_HF=$SFT_BACKUP/hf_ckpts/step_00976
# Tokenizer for every model (identical prompt tokens). The base model's scratch copy was purged too; until
# jobs/download_30b.sbatch has restored it, the SFT checkpoint's tokenizer files (identical Qwen3 tokenizer) are used.
if [ -f "$BASE_HF/config.json" ]; then TOKENIZER_HF=$BASE_HF; else TOKENIZER_HF=$SFT_FINAL_HF; fi

# Final (highest-step) HF checkpoint of a run dir.
final_ckpt() { ls -d "$1"/hf_ckpts/step_* | sort | tail -1; }

# Run registry: run_info NAME sets RUN (run dir with hf_ckpts/) and REF (the model the stage started from: changes
# are measured against it). REF_OVERRIDE=<dir> replaces REF, e.g. REF_OVERRIDE=$BASE_HF for a second stage's
# cumulative change since the base model.
run_info() {
    case $1 in
        sft)  RUN=$SFT_BACKUP; REF=$BASE_HF ;;         # stage 1 of SFT -> RL (backup copy; scratch copy purged)
        grpo) RUN=$GRPO_RUN; REF=$BASE_HF ;;           # stage 1 of RL -> SFT
        sft_grpo) RUN=$SFT_GRPO_RUN; REF=$SFT_FINAL_HF ;;   # stage 2 of SFT -> RL
        grpo_sft) RUN=$SCR/runs/sft_openr1math_idx3k1_qwen3_30b_a3b_grpo_idx3k0; REF=$(final_ckpt "$GRPO_RUN") ;;  # stage 2 of RL -> SFT (SFT_FROM=grpo)
        # Other ablations: add when their runs exist, e.g.
        # sft_frozen) RUN=$SCR/runs/<frozen-router SFT run>; REF=$BASE_HF ;;
        *) echo "unknown run '$1' (see run_info in jobs/configs/eval.sh)"; return 1 ;;
    esac
    REF=${REF_OVERRIDE:-$REF}
}

# LABEL=DIR for every saved HF checkpoint of a run, in step order: run_ckpts PREFIX RUN_DIR
run_ckpts() {
    local prefix=$1 run=$2 d
    for d in "$run"/hf_ckpts/step_*; do
        [ -d "$d" ] && echo "${prefix}_$(basename "$d")=$d"
    done
}

# afai_env for the analysis jobs (probes, parameter diff). Not for the SGLang jobs, which use the container.
activate_afai_env() {
    module reset && module load miniconda && conda activate ~/envs/afai_env
    export PYTHONNOUSERSITE=1
}

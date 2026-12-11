# Configuration of the SFT -> GRPO run (stage 2 of the SFT -> RL pipeline): GRPO on Qwen3-30B-A3B-Base after SFT,
# starting from the SFT run's final checkpoint (step 976), on the GRPO rows of the project's data split:
# OpenR1-Math-220k (default/train) 0-based rows 0, 3, 6, ... (pandas iloc[0::3] -> 31,245 prompts; the same prompt
# file as the GRPO-first run; SFT stages use rows 1, 4, 7, ...), 1 epoch, router trained.
# Everything else as in the GRPO-first run (jobs/configs/grpo_openr1_idx3k0.sh), except the initial weights, the stop
# tokens and the maximum response length (see below).
# Sourced (on the host, after jobs/slime_common.sh) by
#   jobs/convert_sft_final.sbatch                                          (SFT final HF -> torch_dist + dry run)
#   jobs/grpo_openr1_30b.sbatch   jobs/configs/sft_grpo_openr1_idx3k0.sh   (training)
# Data: jobs/prep_openr1_grpo.sbatch (default config; same file as the GRPO-first run).
# Read at job start, so edits apply to already-queued jobs. Settings are documented in
# experiments/sft_grpo_openr1math_idx3k0/SETTINGS.md -- keep the two in sync.

source "$(dirname "${BASH_SOURCE[0]}")/sft_openr1_idx3k1.sh"   # SFT_RUN, SFT_NAME

GRPO_NAME=sft_grpo_openr1math_idx3k0_qwen3_30b_a3b_base
GRPO_DATA_DIR=$SCR/data/openr1_math_grpo                       # = jobs/configs/grpo_openr1_idx3k0.sh
# Read from a sha256-identical copy in the (unpurged) repo dir, data/ (git-ignored); the scratch original is from Oct 26.
GRPO_DATA=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/data/openr1_math_grpo/openr1_math_default_train_idx3k0_grpo.jsonl
GRPO_RUN=${GRPO_RUN:-$SCR/runs/$GRPO_NAME}

# Initial weights = the SFT run's final weights-only HF export. Megatron reads them through a torch_dist conversion
# (jobs/convert_sft_final.sbatch), which is also the KL reference model (--ref-load; coefficient 0, logged only).
# With an empty $GRPO_RUN/ckpt, slime loads --ref-load into the actor with no optimizer state and step 0.
# Read from the sha256-verified project copy (jobs/backup_sft_ckpts.sbatch, job 30931148): the scratch original
# (Oct 13) reaches the 30-day purge before the queued resume jobs start. Real path, since the container binds it.
INIT_HF=/nfs/roberts/project/pi_lz484/$USER/$SFT_NAME/hf_ckpts/step_00976
# Rebuilt Nov 12 from the project copy (jobs/refresh_sft_torch_dist.sbatch, job 33200933: round trip bit-identical,
# dry run PASS); the original ..._torch_dist (convert_sft_final, Oct 27) was near the scratch purge.
INIT_TORCH_DIST=$SCR/ckpt/${SFT_NAME}_step00976_torch_dist_r2

GRPO_ENV=(
    HF_CKPT="$INIT_HF"                    # SGLang's initial weights, tokenizer, and the HF export template
    REF_LOAD="$INIT_TORCH_DIST"
    FREEZE_ROUTER=0                       # router trains (no freezing), as in the SFT run
    PROMPT_DATA="$GRPO_DATA"
    NUM_EPOCH=1                           # 31245 // 32 = 976 steps (1 epoch)
    ROLLOUT_BS=32 N_SAMPLES=8             # 32 prompts x 8 responses per step
    GLOBAL_BS=256                         # = 32 x 8: 1 optimizer step per rollout
    MAX_RESP_LEN=16384                    # SFT model writes R1-length reasoning (GRPO-first run: 8192)
    LR=1e-6
    MAX_TOKENS_PER_GPU=20480              # >= longest prompt (2,072) + MAX_RESP_LEN
    SAVE_INTERVAL=1                       # sft_ckpt.py decides what to save at each step
    TRAIN_ENTRY="$PWD/jobs/lib/sft_ckpt.py"
    SFT_CKPT_DIR="$GRPO_RUN"
    SFT_N_LOG_CKPTS=10
    SFT_SAVE_MARGIN_MIN=45
    SFT_FINAL_FULL=0                      # last step: HF weights only (full + HF together OOM-killed job 30923749)
    PASS_ENV="SFT_CKPT_DIR SFT_N_LOG_CKPTS SFT_LOG_STEPS SFT_FULL_EVERY JOB_END_EPOCH SFT_SAVE_MARGIN_MIN SFT_STOP_AFTER_STEP SFT_STOP_SAVE SFT_FINAL_FULL"
)

GRPO_ARGS=(
    --rm-type math                        # last \boxed{} anywhere in the response vs label
    # Stop at <|im_end|> as well as <|endoftext|>. The checkpoint's EOS (config, generation_config, tokenizer) is only
    # <|endoftext|>, and slime passes no stop ids by default; the SFT model ends its turn with <|im_end|>, so without
    # this SGLang would keep generating an invented next turn (graded by the reward and trained on). Same stop set as
    # the benchmarks (jobs/lib/eval/run_bench.py). The stop token stays in the response (slime: no_stop_trim).
    --rollout-stop-token-ids 151643 151645
    --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
    --sglang-moe-runner-backend triton    # B200's default MoE kernel fails in the read-only image (SETUP.md §5)
    --save-hf "$GRPO_RUN/hf_ckpts/_rollout_{rollout_id}"   # path is a placeholder; sft_ckpt.py picks hf_ckpts/step_NNNNN
    --custom-megatron-init-path sft_ckpt.actor_init
)

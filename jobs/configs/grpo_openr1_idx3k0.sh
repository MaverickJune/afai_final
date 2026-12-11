# Configuration of the Qwen3-30B-A3B-Base GRPO run on OpenR1-Math-220k (default/train), 0-based rows 0, 3, 6, ...
# (pandas iloc[0::3] -> 31,245 prompts, disjoint from the SFT run's iloc[1::3]), 1 epoch, router trained.
# Sourced (on the host, after jobs/slime_common.sh) by jobs/grpo_openr1_30b.sbatch (training),
# jobs/prep_openr1_grpo.sbatch (DRY_RUN argument check) and jobs/test_grpo_ckpt_tiny.sbatch (mechanics test).
# Read at job start, so edits apply to already-queued jobs. Settings are documented in
# experiments/grpo_openr1math_idx3k0/SETTINGS.md -- keep the two in sync.

GRPO_NAME=grpo_openr1math_idx3k0_qwen3_30b_a3b_base
GRPO_DATA_DIR=$SCR/data/openr1_math_grpo
GRPO_DATA=$GRPO_DATA_DIR/openr1_math_default_train_idx3k0_grpo.jsonl
GRPO_DATA_SHA256=869b7ec9169f4978345ed85342ca01901d552404447a2502fd46227f34cdcbea   # prep_openr1_grpo output

# Total optimizer steps. 976 (default) = 1 epoch = the finished run. A larger total (1952 = 2 epochs, 2928 = 3) is an
# EXTENSION: it continues the finished run from its step-976 full checkpoint, same recipe, in its own run dir
# $GRPO_EXT_RUN (seeded once by jobs/restore_grpo_ext.sbatch). A later, larger total continues the same dir
# (1952 -> 2928). Constant LR, no warm-up: the extension is the same trajectory as one longer run.
# See SETTINGS.md "Extension beyond 976 steps".
GRPO_TOTAL_STEPS=${GRPO_TOTAL_STEPS:-976}
GRPO_EXT_RUN=${GRPO_EXT_RUN:-$SCR/runs/${GRPO_NAME}_ext}
if [ "$GRPO_TOTAL_STEPS" = 976 ]; then
    GRPO_RUN=${GRPO_RUN:-$SCR/runs/$GRPO_NAME}
elif [ "$GRPO_TOTAL_STEPS" -gt 976 ] 2>/dev/null; then
    GRPO_RUN=$GRPO_EXT_RUN
else
    echo "GRPO_TOTAL_STEPS=$GRPO_TOTAL_STEPS: use 976 (the finished run) or a larger total (extension)" >&2
    return 1
fi

# Environment for jobs/lib/run_30b.sh and jobs/lib/sft_ckpt.py (passed with `slime_exec env ...`).
# sft_ckpt.py drives both the SFT and the GRPO run; its variables keep the SFT_ prefix.
GRPO_ENV=(
    FREEZE_ROUTER=0                       # router trains (no freezing), as in the SFT run
    PROMPT_DATA="$GRPO_DATA"
    NUM_EPOCH=1                           # 31245 // 32 = 976 steps (1 epoch)
    ROLLOUT_BS=32 N_SAMPLES=8             # 32 prompts x 8 responses per step
    GLOBAL_BS=256                         # = 32 x 8: 1 optimizer step per rollout
    MAX_RESP_LEN=8192
    LR=1e-6
    MAX_TOKENS_PER_GPU=20480
    SAVE_INTERVAL=1                       # sft_ckpt.py decides what to save at each step
    TRAIN_ENTRY="$PWD/jobs/lib/sft_ckpt.py"
    SFT_CKPT_DIR="$GRPO_RUN"
    SFT_N_LOG_CKPTS=10
    SFT_SAVE_MARGIN_MIN=45
    PASS_ENV="SFT_CKPT_DIR SFT_N_LOG_CKPTS SFT_LOG_STEPS SFT_FULL_EVERY JOB_END_EPOCH SFT_SAVE_MARGIN_MIN SFT_STOP_AFTER_STEP SFT_STOP_SAVE SFT_FINAL_FULL"
)

# Extra train.py arguments (override run_30b.sh defaults; argparse keeps the last occurrence).
# No eval during training (sft_ckpt.py requires that); benchmarks run on the saved checkpoints after post-training.
GRPO_ARGS=(
    --rm-type math                        # last \boxed{} anywhere in the response vs label (deepscaler needs </think>)
    --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
    # SGLang's MoE kernel. "auto" picks Triton on H200 but FlashInfer TRT-LLM on B200, which creates a symlink inside
    # the read-only image at startup and fails (Errno 12, job 29879427). Triton on both GPU types.
    --sglang-moe-runner-backend triton
    --save-hf "$GRPO_RUN/hf_ckpts/_rollout_{rollout_id}"   # path is a placeholder; sft_ckpt.py picks hf_ckpts/step_NNNNN
    --custom-megatron-init-path sft_ckpt.actor_init
)

# Extension only (later entries win: `env` keeps the last assignment, argparse the last occurrence).
if [ "$GRPO_TOTAL_STEPS" != 976 ]; then
    GRPO_ENV+=(
        NUM_EPOCH=                        # length = NUM_ROLLOUT steps; epochs 2, 3 reshuffle the same prompts
        NUM_ROLLOUT="$GRPO_TOTAL_STEPS"
        SFT_LOG_STEPS="$(seq -s, 1220 244 "$GRPO_TOTAL_STEPS")"   # HF weights every quarter epoch, + the final step
        SFT_FULL_EVERY=244                # full checkpoint at the same steps (job 29996650 died at step ~641 with none)
    )
    GRPO_ARGS+=(
        # The checkpoint's LR scheduler was built for 976 steps; without this Megatron asserts on the mismatch
        # (OptimizerParamScheduler._check_and_set). LR stays constant 1e-6, weight decay constant 0.1.
        --override-opt-param-scheduler
    )
fi

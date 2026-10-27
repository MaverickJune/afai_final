# SFT → GRPO: GRPO on the SFT model (step 976), OpenR1-Math-220k rows 0, 3, 6, ..., 1 epoch

Stage 2 of the SFT → RL pipeline. Starts from the final checkpoint of `experiments/sft_openr1math_idx3k1/`.
Data split of the project: GRPO stages use rows `iloc[0::3]`, SFT stages use rows `iloc[1::3]`
(base → GRPO: 0, 3, 6, ...; base → SFT: 1, 4, 7, ...; SFT → GRPO: 0, 3, 6, ... (this run); GRPO → SFT: 1, 4, 7, ...).

Single source of truth for the values: `jobs/configs/sft_grpo_openr1_idx3k0.sh` (+ defaults in `jobs/lib/run_30b.sh`).
`resolved_args.json` (this folder) holds every resolved argument, from the dry run in `jobs/convert_sft_final.sbatch`.

## Differences from the GRPO-first run (`experiments/grpo_openr1math_idx3k0/SETTINGS.md`)

Everything not listed here (data file, prompt, reward, algorithm, sampling, batch, optimizer, LR, parallelism,
checkpoint scheme) is identical; see that file.

| | GRPO first (base → GRPO) | this run (SFT → GRPO) | why |
|---|---|---|---|
| Initial weights | base model | SFT `hf_ckpts/step_00976` (HF, SGLang) and its torch_dist conversion `$SCR/ckpt/sft_openr1math_idx3k1_qwen3_30b_a3b_base_step00976_torch_dist` (Megatron, `--ref-load`) | stage 2 of SFT → RL. Fresh optimizer state, step 0 (slime loads `--ref-load` into the actor when the run has no checkpoint of its own) |
| KL reference model (coef 0, logged only) | base model | SFT step 976 | the model the stage starts from |
| Max response length | 8192 | **16384** | the SFT model writes R1-length reasoning (SFT data: median 4.9k tokens, ~20% > 8192; SFT benchmarks: 3.9k tokens on MATH-500, 14k on AIME). Chosen so the cap rarely binds for the starting model, as 8192 does for the base model; measured by `jobs/probe_rollout_length.sbatch` (`rollout_length_probe.json`, this folder). Agreed with the co-author |
| Stop tokens | checkpoint EOS only (`<\|endoftext\|>`) | `--rollout-stop-token-ids 151643 151645` (`<\|endoftext\|>`, `<\|im_end\|>`) | the SFT model ends its turn with `<\|im_end\|>`, which is not the checkpoint's EOS; without it, generation runs on into an invented next turn (graded and trained on). The base model ends with `<\|endoftext\|>` directly (smoke test), so the GRPO-first run is unaffected. Same stop set as the benchmarks |
| Steps | 31,245 // 32 = 976 | same | |

Longest possible sample: 2,072 prompt + 16,384 response = 18,456 tokens ≤ 20,480 tokens per GPU (`--max-tokens-per-gpu`).

## How to run

```bash
P=$(sbatch --parsable jobs/prep_openr1_grpo.sbatch)                                   # data (CPU), shared with GRPO first
C=$(sbatch --parsable --dependency=afterok:$P jobs/convert_sft_final.sbatch)          # SFT final -> torch_dist, dry run (1 GPU)
sbatch --dependency=afterok:$P jobs/probe_rollout_length.sbatch                         # optional: length check (1 GPU)
T=$(sbatch --parsable --dependency=afterok:$C jobs/grpo_openr1_30b.sbatch jobs/configs/sft_grpo_openr1_idx3k0.sh)
```

Resume: the run stops with a full Megatron checkpoint (`ckpt/iter_*`, model + optimizer + RNG + data cursor) when the
48 h job is close to its limit (`STATUS = needs_resume after step N`). Submit the same command again; it continues from
that checkpoint. Follow-up jobs can be queued in advance with `--dependency=afterok:<previous job>`: a job that finds
`STATUS = done` exits immediately.

## Checkpoints (`$GRPO_RUN = $SCR/runs/sft_grpo_openr1math_idx3k0_qwen3_30b_a3b_base`)

As in the GRPO-first and SFT runs (`jobs/lib/sft_ckpt.py`): 10 weights-only bf16 HF checkpoints `hf_ckpts/step_NNNNN/`
at steps 1, 2, 5, 10, 21, 46, 98, 211, 454, 976, plus one full resumable checkpoint `ckpt/iter_NNNNNNN/`
(near each job's time limit and at the end; older ones are deleted after a new one succeeds).
Evaluation: run name `sft_grpo` in `jobs/configs/eval.sh` (changes measured against SFT step 976), benchmarks
`sbatch jobs/eval_bench.sbatch sft_grpo_final`.

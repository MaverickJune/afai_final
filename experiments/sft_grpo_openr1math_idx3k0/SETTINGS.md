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
| Initial weights | base model | SFT `hf_ckpts/step_00976` (HF, SGLang) and its torch_dist conversion `$SCR/ckpt/sft_openr1math_idx3k1_qwen3_30b_a3b_base_step00976_torch_dist` (Megatron, `--ref-load`) | stage 2 of SFT → RL. Fresh optimizer state, step 0 (slime loads `--ref-load` into the actor when the run has no checkpoint of its own). From job 30923749 (resume after step 542) on, same contents at new paths, ahead of the scratch purge: HF from the project backup, `--ref-load` = `..._torch_dist_r2` (rebuilt Nov 12, bit-identical round trip), prompt data from the repo's `data/` (sha256-identical) |
| KL reference model (coef 0, logged only) | base model | SFT step 976 | the model the stage starts from |
| Max response length | 8192 | **16384** | the SFT model writes R1-length reasoning (SFT data: median 4.9k tokens, ~20% > 8192; SFT benchmarks: 3.9k tokens on MATH-500, 14k on AIME). Chosen so the cap rarely binds for the starting model, as 8192 does for the base model. Agreed with the co-author. Measured on the GRPO prompts with the rollout sampling (see below): cut off at 8192 in 35–36%, at 16384 in 5–9% |
| Stop tokens | checkpoint EOS only (`<\|endoftext\|>`) | `--rollout-stop-token-ids 151643 151645` (`<\|endoftext\|>`, `<\|im_end\|>`) | the SFT model ends its turn with `<\|im_end\|>`, which is not the checkpoint's EOS; without it, generation runs on into an invented next turn (graded and trained on): measured 29/32 responses, ~8.7k extra tokens on average. The base model ends with `<\|endoftext\|>` directly (smoke test), so the GRPO-first run is unaffected. Same stop set as the benchmarks |
| Steps | 31,245 // 32 = 976 | same | |

Longest possible sample: 2,072 prompt + 16,384 response = 18,456 tokens ≤ 20,480 tokens per GPU (`--max-tokens-per-gpu`).

## Measured before the run (`jobs/probe_rollout_length.sbatch`, SFT step 976 on random GRPO prompts)

Rollout sampling (temperature 1.0, top-p 1.0, stop at `<|endoftext|>`/`<|im_end|>`), max 16384 new tokens.
`rollout_length_probe.json` (job 30923747, 384 prompts) and `rollout_length_probe_t1.0_p1.0.json` /
`_t0.6_p0.95.json` (job 31012621, 128 prompts each; the second is the benchmark sampling, for comparison):

| | 384 prompts, T 1.0 | 128 prompts, T 1.0 | 128 prompts, T 0.6 / top-p 0.95 |
|---|---|---|---|
| response tokens: mean / median / p90 | 7,349 / 5,884 / 16,107 | 6,884 / 5,638 / 13,688 | 6,543 / 4,553 / 16,384 |
| cut off at 8192 (mean reward with that cap) | 35.9% (0.37) | 35.2% (0.32) | 28.9% (0.35) |
| cut off at 16384 (mean reward with that cap) | 9.1% (0.48) | 4.7% (0.43) | 13.3% (0.42) |
| stopped responses that closed `</think>` first | — | 122 / 122 | 111 / 111 |

The turn structure is intact at the rollout temperature: every response that ended closed its reasoning first.
With `<|endoftext|>` as the only stop (slime's default for this checkpoint), 29 of 32 responses ran on past
`<|im_end|>` into an invented next turn (`</think>` + another solution, ~8.7k tokens on average): hence
`--rollout-stop-token-ids 151643 151645`.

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

## What happened (status, Dec 2)

| Job | Steps | Dates | Hardware | Outcome |
|---|---|---|---|---|
| 30923748 | 1–542 | Nov 7–9 (46.9 h) | 8× B200 | stopped near the time limit as designed: full checkpoint `ckpt/iter_0000541`, STATUS `needs_resume after step 542` |
| 30923749 | 543–976 | Nov 17–19 (39.5 h) | 8× B200 | trained to the last step; **killed by Slurm (host RAM, 1000 GB) while writing the final checkpoints** at 10:46–10:52 on Nov 19. `ckpt/iter_0000975/` is empty, `hf_ckpts/step_00976` was never created, STATUS unchanged |

Available afterwards: the per-step training metrics of all 976 steps (parsed from both job logs into
`train_metrics/train_metrics.csv`), the nine HF checkpoints at steps 1–454, and the full checkpoint at step 541.
The last analysable model is therefore step 454 (47% of the epoch). The final save runs the full Megatron save and
the HF export at the same step; the HF export gathers the whole model on the CPU side on top of the training actors
and the optimizer's CPU states, which is the likely cause of the host OOM (the step-542 save was full-only and fine).
Analysis: `experiments/eval/RESULTS_RL.md`.

**Decision (Dec 2):** training of this run was stopped at this point. Reproducing the lost final checkpoint would
have required another ~2 days on 8 GPUs after a multi-day queue wait, and the group's project fileset is at 100% of
its quota, so no further checkpoint could have been kept. The step-454 model is therefore the final analysed
checkpoint of the GRPO stage; the training curves (steps 1–976) are complete.

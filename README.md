# Disentangling SFT and RL effects in an MoE model

CPSC 4880/5880 final project (Shuang Song, Wonjun Bang). We post-train **Qwen3-30B-A3B-Base** on
OpenR1-Math-220k with SFT and with GRPO, and analyse how each changes the model's weights, experts and routing.

**State (Dec 2026):** all four stages are trained and analysed: SFT and GRPO from the base model, and both
orderings of the two. Each stage is one epoch of 976 steps; the SFT → GRPO run's last saved checkpoint is step 454.
Write-ups:

| Stage | Who | Results | Report |
|---|---|---|---|
| base → SFT | Wonjun Bang | [`experiments/eval/RESULTS_SFT.md`](experiments/eval/RESULTS_SFT.md) | [`REPORT_SFT.pdf`](experiments/eval/REPORT_SFT.pdf) |
| SFT → GRPO | Wonjun Bang | [`experiments/eval/RESULTS_RL.md`](experiments/eval/RESULTS_RL.md) | [`REPORT_RL.pdf`](experiments/eval/REPORT_RL.pdf) (incl. a side-by-side of the two pipelines) |
| base → GRPO, GRPO → SFT | Shuang Song | [`experiments/eval/RESULTS_GRPO_SFT.md`](experiments/eval/RESULTS_GRPO_SFT.md) | — |

Numbers: `experiments/eval/results/` (benchmark summaries per model in `base/`, `sft_final/`, `sft_grpo_final/`,
`grpo_final/`, `grpo_sft_final/`; analysis CSVs in `param_diff/`, `probe/`, `specialization/` per run).
Figures: `experiments/eval/figures/<run>/` (`sft`, `sft_grpo`, `grpo`, `grpo_sft`), all runs on shared axes in `figures/compare/`,
report figures in (a)/(b) pipeline layout in `figures/paper/`.
Training settings and logs: `experiments/<run>/` (`SETTINGS.md`, resolved arguments, `run_meta/`, compressed job logs).

## Setup at a glance

| | SFT (base → SFT, GRPO → SFT) | GRPO (base → GRPO, SFT → GRPO) |
|---|---|---|
| Model | Qwen3-30B-A3B-Base (48 layers, 128 experts, top-8), router trained | same |
| Data | OpenR1-Math-220k `default/train`, rows `iloc[1::3]` (31,244 solutions) | rows `iloc[0::3]` (31,245 prompts); `iloc[2::3]` held out as probe text |
| Steps / batch | 976 steps = 1 epoch, 32 sequences per step | 976 steps, 32 prompts × 8 samples per step |
| Optimiser | AdamW, LR 1e-5 cosine to 1e-6, 5 % warm-up | AdamW, LR 1e-6 constant |
| Objective | next-token loss on the solution | GRPO, binary answer-match reward, no KL term |
| Sampling | — | temperature 1.0; response cap 8k tokens (from base), 16k (from SFT) |
| Parallelism | 1 node × 8 GPUs: TP 4 + sequence parallel, EP 8, DP 2 | same, rollouts via SGLang on the same GPUs |
| Wall time | ≈ 4 h on 8× H200 or B200 | 37 h (8k cap) / 86 h (16k cap) on 8× B200 |

Analysis (1 GPU or CPU per job): weight change per layer, module and expert; KL and routing drift of every log-spaced
checkpoint against the stage's starting model on fixed probe texts; expert math affinity versus update size; seven
benchmarks (MATH-500, GSM8K, AIME24/26, HMMT Feb 26, MMLU, MMLU-Pro). Full settings per run: `experiments/<run>/SETTINGS.md`.

## Layout

| Path | Contents |
|---|---|
| `jobs/*.sbatch` | Slurm jobs (training, tests, evaluation) |
| `jobs/configs/` | Run settings (SFT, GRPO, evaluation paths) |
| `jobs/lib/` | Training launcher (`run_30b.sh`, `sft_ckpt.py`) and data prep |
| `jobs/lib/eval/` | Analysis: benchmarks, KL + routing drift, parameter change, expert specialization |
| `experiments/<run>/SETTINGS.md` | All settings of each training run |
| `experiments/eval/` | Evaluation plan, results, figures |

## Run

Requires the Yale Bouchet cluster: training uses the [slime](https://github.com/THUDM/slime) container,
analysis uses a conda env. Setup is in `env_guide.txt` / `SETUP.md`. Submit from the repo root:

```bash
# training (8 GPUs): data prep -> small mechanics test -> full run
sbatch jobs/prep_openr1_sft.sbatch;  sbatch jobs/test_sft_ckpt_tiny.sbatch;  sbatch jobs/sft_openr1_30b.sbatch
sbatch jobs/prep_openr1_grpo.sbatch; sbatch jobs/test_grpo_ckpt_tiny.sbatch; sbatch jobs/grpo_openr1_30b.sbatch
# second stages: SFT -> GRPO (from the SFT final checkpoint) and GRPO -> SFT (SFT recipe from the GRPO final checkpoint)
sbatch jobs/grpo_openr1_30b.sbatch jobs/configs/sft_grpo_openr1_idx3k0.sh;   SFT_FROM=grpo sbatch jobs/sft_openr1_30b.sbatch
# GRPO beyond 976 steps, continuing the finished run (experiments/grpo_openr1math_idx3k0/SETTINGS.md, "Extension")
sbatch jobs/restore_grpo_ext.sbatch <copy of $SCR>;     GRPO_TOTAL_STEPS=1952 sbatch jobs/grpo_openr1_30b.sbatch

# evaluation (1 GPU or CPU per job), for run "sft" (or grpo, sft_grpo, grpo_sft)
sbatch jobs/prep_eval_bench.sbatch                      # benchmarks + probe texts
sbatch jobs/test_eval_tiny.sbatch                       # known-answer test of the analysis code
sbatch jobs/eval_param_diff.sbatch sft                  # weight change per layer / module / expert
sbatch jobs/eval_probe.sbatch sft                       # KL and routing drift per checkpoint
sbatch jobs/eval_specialization.sbatch sft              # are updates concentrated on math experts?
sbatch jobs/eval_bench.sbatch sft_final                 # benchmarks (also: base, sft_grpo_final, grpo_final, grpo_sft_final)
sbatch jobs/plot_results.sbatch                         # figures: one folder per run + compare/ (all runs)
# SFT -> GRPO stage only: training curves (figs 9-12) and SFT-vs-GRPO figures (13-16), CPU
python jobs/lib/eval/plot_grpo_train.py experiments/sft_grpo_openr1math_idx3k0/train_metrics/train_metrics.csv experiments/eval/figures/sft_grpo
python jobs/lib/eval/plot_grpo_results.py experiments/eval/results experiments/eval/figures/sft_grpo
# report figures (routing change, weight change by depth, per-expert update vs math affinity, KL, concentration), CPU
python jobs/lib/eval/plot_paper_figs.py experiments/eval/results experiments/eval/figures/paper
```

Each step should wait for the one before it (e.g. `sbatch --dependency=afterok:<jobid> ...`).

## Inspect without a cluster

The results are plain files: `experiments/eval/results/` (CSV / JSON summaries) and `experiments/eval/figures/`.
The scoring helpers can be tested anywhere: `python jobs/lib/eval/test_scoring.py`.

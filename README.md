# Disentangling SFT and RL effects in an MoE model

CPSC 4880/5880 final project (Shuang Song, Wonjun Bang). We post-train **Qwen3-30B-A3B-Base** on
OpenR1-Math-220k with SFT and with GRPO, and analyse how each changes the model's weights, experts and routing.

**State (Dec 2026):** all four stages are done and analysed, 976 steps each: SFT and GRPO from the base model, and both
orderings of the two (GRPO → SFT; SFT → GRPO, whose last saved checkpoint is step 454). Write-ups:

| Stage | Who | Results | Report |
|---|---|---|---|
| base → SFT | Wonjun Bang | [`experiments/eval/RESULTS_SFT.md`](experiments/eval/RESULTS_SFT.md) | [`REPORT_SFT.pdf`](experiments/eval/REPORT_SFT.pdf) |
| SFT → GRPO | Wonjun Bang | [`experiments/eval/RESULTS_RL.md`](experiments/eval/RESULTS_RL.md) | [`REPORT_RL.pdf`](experiments/eval/REPORT_RL.pdf) (incl. a side-by-side of the two pipelines) |
| base → GRPO, GRPO → SFT | Shuang Song | [`experiments/eval/RESULTS_GRPO_SFT.md`](experiments/eval/RESULTS_GRPO_SFT.md) | — |

Numbers: `experiments/eval/results/` (benchmark summaries per model in `base/`, `sft_final/`, `sft_grpo_final/`,
`grpo_final/`, `grpo_sft_final/`; analysis CSVs in `param_diff/`, `probe/`, `specialization/` per run).
Figures: `experiments/eval/figures/<run>/` (`sft`, `sft_grpo`, `grpo`, `grpo_sft`), all runs on shared axes in `figures/compare/`.
Training settings and logs: `experiments/<run>/` (`SETTINGS.md`, resolved arguments, `run_meta/`, compressed job logs).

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
```

Each step should wait for the one before it (e.g. `sbatch --dependency=afterok:<jobid> ...`).

## Inspect without a cluster

The results are plain files: `experiments/eval/results/` (CSV / JSON summaries) and `experiments/eval/figures/`.
The scoring helpers can be tested anywhere: `python jobs/lib/eval/test_scoring.py`.

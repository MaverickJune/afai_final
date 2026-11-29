# SFT → GRPO stage: what the results show, and how to read them

Stage analysed: GRPO on the SFT model (`experiments/sft_openr1math_idx3k1/`, step 976) with OpenR1-Math-220k rows
`iloc[0::3]` (31,245 prompts, 1 epoch = 976 steps of 32 prompts × 8 samples, binary `math` reward, LR 1e-6, router
trainable; settings in `experiments/sft_grpo_openr1math_idx3k0/SETTINGS.md`). Every comparison in sections 2–5 is
**GRPO checkpoint vs. the SFT model it started from** (`REF = SFT step 976`), i.e. the second stage's own effect.
The SFT stage is written up in `RESULTS_SFT.md`; the two files use the same analyses and checkpoint steps.

Figures: `experiments/eval/figures/` (Figs. 9–12 are new; Figs. 1–8 are the SFT stage).
Numbers: `experiments/sft_grpo_openr1math_idx3k0/train_metrics/` (training curves) and `experiments/eval/results/`
(checkpoint analyses). Method details: `experiments/eval/PLAN.md`.

---

## 0. What exists, and what was lost

The run trained all 976 steps in two Slurm jobs (30923748: steps 1–542, Nov 7–9; 30923749: steps 543–976,
Nov 17–19, resumed from the full checkpoint at step 542). **The final save failed**: while writing the step-976
checkpoints the node ran out of host memory (1,000 GB; Slurm `OUT_OF_MEMORY`) and the job was killed. Nothing from
the second job reached disk. What is available:

| Artifact | Status |
|---|---|
| Per-step training metrics, steps 1–976 | complete (parsed from the two job logs: reward, response length, truncation, KL to the SFT model, entropy, grad norm, …) |
| Weights-only HF checkpoints at steps 1, 2, 5, 10, 21, 46, 98, 211, **454** | on scratch (57 GB each; expire ~Dec 7–9 under the 30-day purge) |
| HF checkpoint at step 976 | **lost** (never written) |
| Full Megatron checkpoint at step 541 | on scratch (399 GB), resumable |

So the checkpoint analyses (sections 2–5) cover steps 1–454, i.e. **47% of the epoch**, and the last analysable model
is step 454. Section 1 covers the whole run. The training curves show that the model at step 454 already has
most of the reward gain of the run (section 1), but the KL/entropy curves show it keeps moving after that, so
numbers at step 454 are a lower bound on the stage's total effect.

Scratch was also purged on Nov 16/23 (base model, the SFT run's scratch checkpoints, benchmark data, earlier eval
outputs). The SFT checkpoints are in the project backup; the eval registry (`jobs/configs/eval.sh`) now points there.

---

## 1. Training curves (Figs. 9–12, `train_metrics/train_metrics.csv`, `grpo_train_windows.csv`)

**What is measured.** At every step, 32 new prompts (each prompt is seen once in the epoch) × 8 samples at
temperature 1.0, up to 16,384 response tokens. `reward` = share of the 256 samples whose last `\boxed{}` matches
the label (the GRPO reward; identical to the benchmark grader). Since every step's prompts are unseen, the
training reward is an honest, continuously measured held-out accuracy on OpenR1 prompts (but on a *moving*
random sample of 32 prompts per step, so single steps are noisy: ±0.09 step-to-step SD; read the 25-step mean).

| steps | reward | response tokens (mean / median) | cut off at 16k | KL(policy ‖ SFT) | entropy | all 8 wrong / all 8 right (of 32 prompts) |
|---|---|---|---|---|---|---|
| 1–10 | 0.502 | 6,822 / 5,545 | 8.8% | 0.0011 | 0.377 | 11.9 / 11.7 |
| 11–100 | 0.472 | 6,900 / 5,600 | 8.0% | 0.0015 | 0.380 | 13.0 / 10.4 |
| 101–200 | 0.495 | 6,375 / 5,030 | 5.1% | 0.0023 | 0.379 | 12.4 / 10.5 |
| 201–300 | 0.498 | 6,344 / 5,137 | 4.2% | 0.0039 | 0.373 | 11.6 / 10.6 |
| 301–400 | 0.507 | 6,429 / 5,158 | 5.0% | 0.0056 | 0.356 | 11.4 / 11.0 |
| 401–500 | 0.573 | 6,754 / 5,565 | 5.6% | 0.0086 | 0.365 | 9.4 / 13.0 |
| 501–600 | 0.578 | 6,940 / 5,790 | 6.3% | 0.0110 | 0.355 | 9.2 / 12.9 |
| 601–700 | 0.577 | 7,367 / 6,363 | 7.7% | 0.0131 | 0.357 | 9.6 / 13.5 |
| 701–800 | 0.588 | 6,877 / 5,805 | 4.9% | 0.0139 | 0.361 | 9.1 / 13.5 |
| 801–900 | 0.586 | 7,053 / 6,082 | 5.5% | 0.0173 | 0.348 | 9.0 / 13.5 |
| 901–976 | 0.602 | 6,755 / 5,726 | 4.7% | 0.0216 | 0.319 | 9.0 / 14.2 |

**How to read it.**

- **Accuracy on new OpenR1 prompts rises from 0.475 ± 0.009 (first 100 steps) to 0.598 ± 0.008 (last 100 steps),
  +12 points** (a linear fit gives +1.5 points per 100 steps; 50-step moving mean: minimum 0.46 around step 15,
  maximum 0.62 around step 900). For scale: the dataset's own R1 reference solutions earn this reward on 60.8% of
  these prompts (`SETTINGS.md`; labels of MCQ rows are often not in the boxed format), so the run ends at about the
  reference-solution ceiling of the grader. The start value matches the pre-run probe of the SFT model on random
  GRPO prompts (0.43–0.48 with the 16k cap).
- **The gain is not gradual.** The reward is flat at 0.47–0.51 for the first ~380 steps, then rises by ~7 points
  between steps ~380 and ~450 and stays on a slower upward trend afterwards (Fig. 9). Of the saved checkpoints,
  step 211 sits before the rise (0.487 ± 25-step window) and step 454 just after it (0.577), so **the pair
  211 → 454 brackets the main behavioural change** of the run.
- **Where the gain comes from (Fig. 12):** the share of prompts the model gets right in all 8 samples rises from
  33% to 44%, and the share it gets wrong in all 8 falls from 40% to 28%. The share of "mixed" prompts (the only ones
  that produce a GRPO gradient) stays at 27–29% throughout. GRPO converts prompts from never-solved to
  always-solved, while the pool of partially-solved prompts it learns from does not shrink.
- **Response length does not change.** Mean 6,906 ± 83 tokens in the first 100 steps vs. 6,823 ± 79 in the last
  100; median ~5.6k throughout (Fig. 10). This differs from the usual picture of RL on a base model, where length
  grows for hundreds of steps: the SFT model already writes R1-length reasoning, and GRPO neither lengthens nor
  shortens it. The truncation rate falls from 8.0% to 4.9%: fewer responses run into the 16k cap (truncated
  responses are almost always graded wrong, so this is part of the reward gain). Step-level correlation of reward
  with mean length is −0.17 and with truncation −0.23: long/truncated batches are the hard ones.
- **Drift from the SFT model is small and grows steadily (Fig. 11).** KL(policy ‖ SFT), measured on the policy's own
  samples (`train/kl_loss`, coefficient 0, logged only), is at its noise floor of 0.0012 nats/token through step
  ~50 (that floor is the train/inference log-prob mismatch; it is already present at step 1, where the weights are
  essentially unchanged), reaches 0.0032 at step 211, 0.0087 at step 454 and 0.021–0.027 at the end. For
  comparison, **SFT moved the base model by 0.22–0.30 nats/token** on probe text (`RESULTS_SFT.md` §1): the GRPO
  stage's output drift after a full epoch is ~10× smaller than the SFT stage's, on the metric most favourable to
  GRPO (its own samples). The probe-text KL at the saved checkpoints (section 2) is the like-for-like number.
- **Entropy falls late**: 0.380 nats/token in the first 100 steps, 0.37 at step 454, 0.323 in the last 100 (−15%),
  with most of the drop after step 700. The policy becomes more deterministic only once the reward has stopped
  rising fast; there is no entropy collapse.
- **Optimisation is tame**: gradient norm median 0.045 (clip 1.0), one spike (1.5 at step 48), PPO clip
  fraction 0 at every step (one optimizer step per rollout, so the policy never moves outside the trust region),
  constant LR 1e-6.

**Takeaway for the SFT-vs-RL question.** On the SFT model, one epoch of GRPO raises in-distribution accuracy by
12 points, converts unsolved prompts into reliably solved ones, and does so with an output-distribution drift
roughly an order of magnitude below the SFT stage's, without changing response length or (until late) entropy.
This is the behavioural side of "RL amplifies, SFT replaces" (Rajani et al.); sections 2–5 test whether the
*parameter*-side claims (smaller, sparser updates; different layer/expert distribution) also hold in the MoE.

---

## 2. Output drift on probe text: KL divergence (`results/probe/sft_grpo/kl.csv`)

*To be filled when `eval_probe` (job 35112687) finishes.* Same probes and method as `RESULTS_SFT.md` §1, reference =
SFT step 976, checkpoints 1–454. The number to compare against: SFT step 454 vs. base was 0.19–0.25 (math) and
~0.25 (general).

## 3. Routing drift (`results/probe/sft_grpo/routing.csv`)

*To be filled (same job).* SFT reference at step 454: ~13–15% of expert choices changed, ~95% of it through the
router's inputs, router weights alone 1–2%. Noise floor ~2.5%.

## 4. Parameter change (`results/param_diff/sft_grpo/param_diff_modules.csv`)

*To be filled when `eval_param_diff` finishes.* SFT reference at step 454: ~0.6–0.8% relative change, flat over
depth for experts, router changing most in late layers.

## 5. Expert specialization (`results/specialization/specialization_sft_grpo.csv`)

*To be filled when `eval_specialization` finishes.* SFT reference: rank correlation +0.35, top-10% math experts
get 11.2% of update energy, Gini 0.2 (spread, not localized).

## 6. Benchmarks: SFT step 976 vs. SFT → GRPO step 454 (`results/sft_grpo_final/`)

*To be filled when `eval_bench sft_grpo_final` (job 35112688) finishes.* Same protocol as `RESULTS_SFT.md` §5
(temperature 0.6, top-p 0.95, 30k tokens; the SFT numbers there are the baseline). Note the model evaluated is step
454, not the end of the epoch.

---

## 7. Limitations to state

- The final checkpoint (step 976) was lost; the last analysable model is step 454 (47% of the epoch, after the main
  reward rise but before the late entropy drop and the second half of the KL growth). All checkpoint results are
  therefore lower bounds on the full stage's effect; the training curves cover the full run.
- The training reward is measured on 32 new prompts per step at temperature 1.0 with a 16k cap; it is an
  in-distribution number, not a benchmark.
- One run, one seed; GRPO's inherent step-to-step noise is ±0.09 in reward.
- The KL logged during training is on the policy's own samples and includes a ~0.0012 nats/token train/inference
  mismatch floor; probe-text KL (section 2) is the comparable quantity to the SFT stage.
- The GRPO-first run (base → GRPO) and the GRPO → SFT ordering of the proposal were not run; the comparison here is
  SFT (stage 1) vs. GRPO-on-SFT (stage 2), i.e. the two stages of the SFT → RL pipeline on the same model family and
  disjoint thirds of the same data.

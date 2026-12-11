# SFT → GRPO stage: what the results show, and how to read them

Stage analysed: GRPO on the SFT model (`experiments/sft_openr1math_idx3k1/`, step 976) with OpenR1-Math-220k rows
`iloc[0::3]` (31,245 prompts, 1 epoch = 976 steps of 32 prompts × 8 samples, binary `math` reward, LR 1e-6, router
trainable; settings in `experiments/sft_grpo_openr1math_idx3k0/SETTINGS.md`). Every comparison in sections 2–5 is
**GRPO checkpoint vs. the SFT model it started from** (`REF = SFT step 976`), i.e. the second stage's own effect.
The SFT stage is written up in `RESULTS_SFT.md`; the two files use the same analyses and checkpoint steps.

Figures: `experiments/eval/figures/sft_grpo/` (Figs. 9–16; the SFT stage's Figs. 1–8 are in `figures/sft/`, and
`figures/compare/` puts all four runs on shared axes).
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
| HF checkpoints at steps 10–454 | also backed up to the project directory (`/nfs/roberts/project/pi_lz484/wb379/`, 6 × 57 GB) |

So the checkpoint analyses (sections 2–5) cover steps 1–454, i.e. **47% of the epoch**, and the last analysable model
is step 454. Section 1 covers the whole run. The training curves show that the model at step 454 already has
most of the reward gain of the run (section 1), but the KL/entropy curves show it keeps moving after that, so
numbers at step 454 are a lower bound on the stage's total effect.

Training was stopped here (Dec 2): re-running the lost end of the epoch would have cost another ~2 days on
8 GPUs after a multi-day queue wait, and the group's project storage is at its quota, so no further checkpoint
could have been kept. Step 454 is the final analysed checkpoint of this stage.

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
- **The gain is not gradual.** The reward is flat at 0.47–0.51 for the first ~400 steps, then jumps: 0.505 in
  steps 381–400 vs. 0.599 in steps 401–420, and the best single step-function fit to the whole curve splits it at
  step 398 (0.493 before, 0.583 after). After the jump the trend is slow (+2 points over the remaining 570 steps).
  The jump is not a change in the prompts: the share of multiple-choice prompts per step is 0.17–0.20 on both sides
  of it (checked in the seeded shuffle order and in file order), prompt lengths are flat, and the hidden-state
  drift metrics (KL to the SFT model, policy log-probs, entropy, response length, truncation) are all continuous
  across step 400. A discrete behavioural switch that costs little KL, such as a change in how the final answer is
  presented, would fit this pattern. The step-454 benchmarks (section 6) do show two such format-level changes
  relative to the SFT model: fewer responses run out of tokens on free-response math (AIME truncation 17 → 11%),
  and on multiple-choice math the model now often boxes the computed number instead of the option letter. Whether
  either coincides with step ~400 cannot be checked, since the training rollouts themselves were not saved. Of the saved checkpoints, step 211 sits before the jump (0.487 in a ±25-step window) and step 454 after it
  (0.577), so **the pair 211 → 454 brackets the main behavioural change** of the run.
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

## 2. Output drift on probe text: KL divergence (Fig. 14, `results/probe/sft_grpo/kl.csv`)

**What is measured.** As in `RESULTS_SFT.md` §1: fixed text through both models (teacher forcing), per-token
KL(reference ‖ checkpoint) in nats, reference = SFT step 976; probes = 300 held-out OpenR1 solutions (1.03M tokens),
MATH-500 with human solutions, 300 MMLU questions (general text). The SFT rows are the SFT stage vs. the base model.

| probe | run | step 10 | step 46 | step 98 | step 211 | **step 454** | step 976 |
|---|---|---|---|---|---|---|---|
| Held-out OpenR1 math | SFT | 0.005 | 0.150 | 0.192 | 0.212 | 0.243 | 0.252 |
| | GRPO | 0.0014 | 0.0015 | 0.0018 | 0.0032 | **0.0084** | lost |
| MATH-500 | SFT | 0.002 | 0.176 | 0.209 | 0.187 | 0.210 | 0.216 |
| | GRPO | 0.0010 | 0.0010 | 0.0029 | 0.0036 | **0.0130** | lost |
| General text (MMLU) | SFT | 0.004 | 0.053 | 0.089 | 0.223 | 0.261 | 0.305 |
| | GRPO | 0.0018 | 0.0019 | 0.0018 | 0.0021 | **0.0030** | lost |

**How to read it.**
- **Floor.** GRPO's step-1 checkpoint already differs from the reference by 0.0010–0.0018 nats/token (the SFT
  stage's step 1 was bit-identical to its reference, step 2 showed the same ~0.001–0.004 floor). This is the bf16
  perturbation floor of a single tiny update, not learning; read GRPO values relative to it.
- **GRPO's output drift is 20–90× smaller than SFT's at the same step**: 0.008 vs. 0.24 on held-out math, 0.013 vs.
  0.21 on MATH-500, 0.003 vs. 0.26 on general text (step 454). Above the floor, GRPO has moved the predictions on
  math text by ~0.007–0.012 nats/token after 454 steps, which is where **SFT was after ~10 steps**.
- **GRPO's drift is math-specific; SFT's was not.** For SFT, the drift on general text overtook the drift on math
  text by step 211 and ended largest (0.30 vs. 0.22–0.25). For GRPO, general text barely moves (0.0030, i.e.
  +0.0012 above its floor) while math text moves 4–7× more above its floor. GRPO changes the model where it was
  trained and leaves non-math prediction alone; SFT changed non-math prediction *more* than math prediction.
- **Timing.** Nothing measurable until step ~98; the drift then grows with the reward curve (section 1): ×1.8 from
  211 to 454 on held-out math, ×3.6 on MATH-500. The MATH-500 number is the most asymmetric (forward KL 0.013,
  reverse 0.008, sequence-mean 0.024): the change is concentrated in a subset of tokens/sequences, consistent with a
  targeted behavioural change rather than a uniform shift. The training-time KL on the model's own samples at step
  454 is 0.0087 (section 1), the same size as the held-out-math probe value, so the two measurements agree.

## 3. Routing drift (Fig. 14, `results/probe/sft_grpo/routing.csv`)

**What is measured.** As in `RESULTS_SFT.md` §2: per token and layer, the share of the 8 chosen experts that differ
from the reference model's choice; decomposed into the part caused by changed router *inputs* (reference router on
checkpoint hidden states) and the part caused by the router *weights* (checkpoint vs. reference router on the same
hidden states). Noise floor: ~2.3–2.5% of choices flip under any perturbation (near-ties between the 8th and 9th
expert); the SFT stage hit that floor at step 2, GRPO at step 1.

| step 454, mean over 48 layers | changed overall | from inputs only | from router weights only | expert-load JS divergence |
|---|---|---|---|---|
| **SFT** held-out math / MATH-500 / general | 14.0% / 15.5% / 14.2% | 13.7 / 15.5 / 14.1% | 2.1 / 1.4 / 0.7% | 0.005–0.007 |
| **GRPO** held-out math / MATH-500 / general | **3.2% / 3.2% / 1.6%** | 3.2 / 3.2 / 1.6% | **0.14 / 0.09 / 0.04%** | < 0.0001 |
| GRPO step-1 floor | 2.3% / 2.4% / 1.2% | same | 0.00% | 0 |

**How to read it.**
- **GRPO leaves routing essentially unchanged.** After 454 steps, 3.2% of expert choices differ on math text and
  1.6% on general text, against floors of 2.3% and 1.2%: about **1 choice in 100 above the noise floor** on math,
  1 in 300 on general text. SFT at the same step had moved 1 in 7 (11–13 points above its floor).
- **The router weights themselves do almost nothing in either run**, but the contrast in degree is large: router
  weights alone re-route 0.04–0.14% of choices under GRPO vs. 0.7–2.1% under SFT. In both runs essentially all
  routing change comes through the hidden states (inputs-only ≈ total). The freezing-the-router ablation of the
  proposal would therefore change little in either stage, and nothing measurable under GRPO.
- **Depth.** GRPO's (small) routing change grows monotonically with depth: 0.3% at layer 0, 2.0% in layers 1–11,
  3.8% in layers 24–35, 4.8% in layers 44–47 (held-out math); the router-weight part grows from 0.05% to 0.47%. SFT
  was flat at ~13.5–14% from layer 1 on, with a late-layer peak (17.7%, router part 5.8%). Both runs concentrate
  router *learning* in the last layers (also seen in the weight change, section 4), but only SFT changes routing
  throughout the network.
- **Expert load is untouched** by GRPO (Jensen-Shannon divergence of per-expert token shares < 10⁻⁴ vs. SFT's
  0.005–0.007): GRPO neither re-balances nor re-assigns the experts' workload.
- **Over training:** GRPO's held-out-math routing change stays at the floor (2.26–2.42%) through step 98, reaches
  2.6% at step 211 and 3.2% at step 454, i.e. it starts moving only once the reward does (section 1), and it is still
  rising at the last available checkpoint.

## 4. Parameter change (Fig. 13, `results/param_diff/sft_grpo/param_diff_modules.csv`)

**What is measured.** As in `RESULTS_SFT.md` §3: for every weight matrix the relative change ‖W_ckpt − W_ref‖ / ‖W_ref‖
(normalised Frobenius norm), reference = SFT step 976, in fp32; per (layer, module), experts pooled per layer. The
tables below aggregate modules by a parameter-count-weighted RMS of these relative changes. The SFT column is the
SFT stage measured against the base model at the same step, from the earlier analysis.

**Size, at the same step (relative change, %):**

| step | 5 | 10 | 21 | 46 | 98 | 211 | 454 | 976 |
|---|---|---|---|---|---|---|---|---|
| SFT (vs. base) | 0.001 | 0.007 | 0.045 | 0.161 | 0.325 | 0.504 | 0.686 | 0.759 |
| GRPO (vs. SFT) | 0.002 | 0.003 | 0.005 | 0.008 | 0.014 | 0.024 | **0.043** | lost |

| module, step 454 | SFT | GRPO | SFT / GRPO |
|---|---|---|---|
| expert MLPs (gate/up/down) | 0.689% | 0.042% | 16× |
| attention q/k/v/o | 0.708% | 0.058% | 12× |
| router | 0.722% | 0.073% | 10× |
| embeddings | 0.246% | 0.018% | 14× |
| LM head | 0.656% | 0.017% | **39×** |
| norms | 0.355% | 0.032% | 11× |

**How to read it.**
- **GRPO moves the weights ~16× less than SFT did by the same step.** After 454 GRPO steps the model is 0.043%
  away from the SFT model; SFT was that far from the base model after ~21 steps. In RMS-per-entry terms the GRPO
  update is ~1.3×10⁻⁵ vs. SFT's ~2×10⁻⁴.
- **Different time course.** SFT's change grows fast and saturates (0.16% at step 46, 0.69% at 454, 0.76% at 976).
  GRPO's grows slowly and does not saturate: ×1.7–1.8 per log-spaced checkpoint (×2.15 steps), i.e. roughly
  ∝ step^0.6–0.7, between a random walk (0.5) and a straight drift (1.0). Extrapolated to step 976 that is ~0.07%,
  still ~10× below SFT.
- **Where it writes is similar in shape, different in two places.** Like SFT, GRPO's expert-MLP change is flat across
  depth (0.039–0.048% in every layer; slightly *lower* in the last five layers, 0.032–0.035%), and its router
  change rises with depth (0.034% in layers 0–11 → 0.116% in layers 36–47, a 3.4× gradient vs. SFT's 2.7×). The
  router is the module GRPO changes most, relative to its size (1.7× the experts' relative change; for SFT the
  router and experts change equally). The LM head is the clearest contrast: SFT changed it as much as any other
  matrix (0.66%, consistent with learning a new output format and vocabulary usage), GRPO barely touches it
  (0.017%, 39× less, the smallest ratio-adjusted change of any module). Attention k/o in the last 12 layers are
  slightly emphasised in both runs.
- Updates are dense in both runs in the sense of the per-module norms; whether GRPO's are sparser *within* a layer
  (Rajani et al.'s finding on dense models) is in section 5 (per-expert distribution).

**Caveat.** The two stages use different learning rates: SFT peak 1×10⁻⁵ with warm-up and cosine decay (mean
~6×10⁻⁶ over the run), GRPO constant 1×10⁻⁶. Part of the 10–16× size gap is the ~6–10× LR gap, which is the
standard practice both stages follow (slime's and most published recipes use ~1e-6 for GRPO and ~1e-5 for SFT),
not a controlled variable. The *shape* comparisons (depth profile, module ratios, growth law) do not depend on
the LR scale; the magnitude comparison should be read as "SFT-as-practised vs. GRPO-as-practised".

## 5. Expert specialization: are GRPO's updates localized to "math experts"? (Fig. 15, `results/specialization/specialization_sft_grpo.csv`)

**What is measured.** As in `RESULTS_SFT.md` §4: each expert's *math affinity* in the reference model (log share of
math-probe tokens − log share of general-probe tokens; here measured on the SFT model, the stage's reference), its
*update size* (relative weight change divided by the layer median), and per layer the rank correlation between the
two, the share of update energy in the 10% most math-affine experts (0.10 = no preference), the Gini of update
energy over the 128 experts (0 = all equal), and the largest update over the median. Means over the 48 layers:

| step 454 | rank corr(affinity, update) | energy in top-10% math experts | Gini over experts | max / median update |
|---|---|---|---|---|
| SFT (vs. base) | +0.35 (positive in 48/48 layers) | 11.2% | 0.20 | 1.3 |
| GRPO (vs. SFT) | +0.34 (positive in 46/48 layers) | 11.4% | **0.43** | **1.9** |

Over training (GRPO): Gini 0.50 → 0.48 (step 21) → 0.45 (98) → 0.43 (454), still falling; top-10% share 0.14 →
0.12 → 0.11; correlation +0.43 → +0.36 → +0.34. (SFT: Gini 0.55 at step 10 → 0.37 at 46 → 0.20 from step 211 on.)

**How to read it.**
- **Neither stage concentrates its updates in the math-specialized experts.** The 10% most math-affine experts
  receive 11% of the update energy in both runs, barely above the 10% of no preference, and the affinity–update
  correlation is the same moderate +0.34 to +0.35. As in the SFT analysis, this correlation comes from the low end:
  experts the reference model rarely routes math tokens to get little gradient (an expert is only updated through
  tokens routed to it), not from math experts getting extra-large updates. The proposal's "localized to a subset
  of specialized experts" hypothesis is rejected for GRPO as it was for SFT.
- **GRPO's updates are, however, more unequal across experts at the same step**: Gini 0.43 vs. 0.20, the largest
  expert update is 1.9× the layer median vs. 1.3×. Read with the time courses, this is mostly a matter of how far
  each run has progressed: SFT's Gini was also ~0.5 early (steps 5–21) and fell to 0.2 only once every expert had
  accumulated many updates (step ~100+). GRPO at step 454 has the update magnitude SFT had at step ~21 (section 4),
  and its Gini (0.43) matches SFT's at that stage (0.37–0.53). The inequality reflects how many tokens each expert
  has seen under the on-policy data so far; GRPO's much smaller per-step movement means it stays in the
  "unequal" regime for the whole epoch. This is the MoE analogue of Rajani et al.'s "GRPO updates are sparser":
  true at matched training time, and explained by magnitude rather than by a different choice of experts.
- The two layers with negative correlation under GRPO are in the last block (layers 36–47, where the mean
  correlation is only +0.11 vs. +0.40 elsewhere); SFT also had its weakest correlation there (+0.23). In the last
  layers the update size is least related to the base model's math/general routing.
- Caveat (as before): the general-text probe is small (31k tokens), so affinities are noisy, and the step-1 row of
  GRPO already shows Gini 0.50 and correlation +0.43 from a bf16-floor-sized update, so the early GRPO rows are
  dominated by which experts received any gradient at all.

## 6. Benchmarks: SFT step 976 vs. SFT → GRPO step 454 (Fig. 16, `results/sft_grpo_final/`)

Job 35112688 (1 H200, 7.4 h, Nov 30). Same protocol as `RESULTS_SFT.md` §5: zero-shot, base chat template,
"reason step by step … `\boxed{}`" prompt, temperature 0.6, top-p 0.95, up to 30k response tokens (16k for GSM8K /
MMLU / MMLU-Pro), accuracy = mean over samples (avg@n) with a 95% CI over questions. The GRPO model evaluated is
**step 454** (the last saved checkpoint, 47% of the epoch), not the end of the run; the SFT model is its own final
step 976. Base and SFT numbers are from `RESULTS_SFT.md`.

| Benchmark | questions × samples | Base | SFT (step 976) | SFT → GRPO (step 454) | GRPO − SFT (±95% CI of the difference) | pass@n SFT → GRPO |
|---|---|---|---|---|---|---|
| MATH-500 | 500 × 4 | 75.4 ± 3.0% | 91.3 ± 2.1% | **91.5 ± 2.0%** | +0.2 ± 2.9 | pass@4 95.6 → 96.6% |
| GSM8K | 1,319 × 1 | 86.9 ± 1.8% | 94.2 ± 1.3% | **95.4 ± 1.1%** | +1.2 ± 1.7 | — |
| AIME 2024 | 30 × 16 | 16.7 ± 8.1% | 50.0 ± 13.5% | **52.9 ± 13.3%** | +2.9 ± 19.0 | pass@16 83.3 → 83.3% |
| AIME 2026 | 30 × 16 | 10.8 ± 8.8% | 45.8 ± 13.6% | **51.2 ± 13.9%** | +5.4 ± 19.4 | pass@16 76.7 → 83.3% |
| HMMT Feb 2026 | 33 × 16 | 5.1 ± 5.2% | 26.3 ± 13.2% | **27.7 ± 13.7%** | +1.3 ± 19.0 | pass@16 45.5 → 54.5% |
| MMLU | 14,042 × 1 | 66.1 ± 0.8% | **84.2 ± 0.6%** | 82.9 ± 0.6% | −1.4 ± 0.9 | — |
| MMLU-Pro | 12,032 × 1 | 53.0 ± 0.9% | **74.3 ± 0.8%** | 71.6 ± 0.8% | −2.6 ± 1.1 | — |

Response statistics, SFT step 976 → GRPO step 454:

| Benchmark | mean response tokens | hit the token limit | no boxed answer (counted wrong) | accuracy among answered |
|---|---|---|---|---|
| MATH-500 | 3,909 → 3,725 | 2.5 → 2.2% | 2.1 → 1.7% | 93.4 → 93.1% |
| GSM8K | 1,326 → 1,384 | 1.2 → 1.1% | 1.1 → 0.7% | 95.2 → 96.0% |
| AIME 2024 | 14,027 → 12,063 | 17.1 → 10.6% | 16.5 → 9.6% | 59.9 → 58.5% |
| AIME 2026 | 13,813 → 12,012 | 17.3 → 12.9% | 17.1 → 12.5% | 55.3 → 58.6% |
| HMMT Feb 2026 | 17,947 → 15,500 | 29.0 → 19.3% | 28.0 → 17.8% | 36.6 → 33.6% |
| MMLU | 1,836 → 1,518 | 3.7 → 2.0% | 0.9 → 2.2% | 84.9 → 84.7% |
| MMLU-Pro | 3,952 → 3,361 | 9.0 → 5.2% | 3.4 → 6.5% | 76.9 → 76.6% |

**How to read it.**
- **Math benchmarks: small, consistent gains, none individually significant.** All five math sets move up
  (+0.2 to +5.4 points), but every difference is inside its confidence interval; the contest sets have only 30–33
  questions. This is a much smaller effect than the +12 points seen on the training distribution (§1). Two reasons:
  (i) the training reward is at temperature 1.0 with a 16k cap, where the SFT model was badly hurt by truncation
  (half of the in-distribution gain was a halving of truncation); at temperature 0.6 / 30k the SFT model already
  answers most questions, so there is less to recover; (ii) the SFT model's MATH-500 and GSM8K scores are near the
  ceiling (91–94%).
- **What GRPO did change on the contests is efficiency, not the ceiling.** Mean response length drops 13–14% on the
  AIME/HMMT sets, the truncation rate drops by a third (17 → 11–13%, 29 → 19%), and the no-answer rate with it. This
  is the benchmark-side echo of the training curve (§1): the policy learned to finish within the budget. Accuracy
  among the answered samples is unchanged (±3 points, noise at n = 30), i.e. the extra correct answers come from
  responses that previously ran out of tokens, not from solving harder problems. pass@16 rises on AIME 2026
  (77 → 83%) and HMMT (45 → 55%) and is flat on AIME 2024.
- **MMLU / MMLU-Pro fall by 1.4 / 2.6 points. This is a real loss of score; its cause is an answer-format habit,
  not forgetting.** Unanswered questions count as wrong, so the drop stands as reported. Diagnostically, the no-answer
  rate rises by the same amount (0.9 → 2.2%, 3.4 → 6.5%), while accuracy on the questions that do get a letter is
  unchanged (84.9 → 84.7%, 76.9 → 76.6%): the model has not lost knowledge, it fails to state its choice in the
  required form. The drop is concentrated in the *mathematical* MMLU subjects: elementary
  mathematics −22 points, high-school mathematics −20, college mathematics −8 on MMLU; math −14, physics −5 on
  MMLU-Pro; the 40 non-quantitative MMLU subjects move by −3.4 to +5.9 with mean ≈ 0. In the per-sample outputs
  (`$SCR/eval/bench/sft_grpo_final/mmlu*.samples.jsonl`) the GRPO model's "no answer" on these questions is almost
  always a `\boxed{}` containing the computed *number* instead of the option letter (elementary mathematics: 23.5% no
  answer, 83 of 89 of them box a number; MMLU-Pro math: 16.4% no answer, 172 of 222 box a number). The binary math
  reward in training only ever saw numeric/expression answers, so the policy strengthened "box the value" and applies
  it to multiple-choice math questions too. This is the one measurable side-effect of the GRPO stage, and it is
  confined to the trained domain (math), consistent with the probe-KL result that GRPO's output drift is
  math-specific (§2). On general knowledge there is no regression.
- **Benchmark data versions (caveat).** Base and SFT were benchmarked in October on MathArena revisions `d2de22f`
  (AIME 2026) / `02fba4f` (HMMT); the GRPO model in November on `d61f486` / `589a53f` (re-downloaded after the
  scratch purge; `bench_manifest.json` history). The colleague's comparison of the uploads: AIME 2026 content
  unchanged, one HMMT problem/answer changed (≈ 3 points of 33). HMMT differences of that size, including part of
  the pass@16 rise (45.5 → 54.5%), are not interpretable.
- **Against the colleague's RL-first pipeline** (`RESULTS_GRPO_SFT.md` §5; summaries in
  `results/grpo_final/`, `results/grpo_sft_final/`): their GRPO → SFT final scores 91.4 / 94.6 / 50.4 / 47.9 / 26.7 / 84.3 / 74.7
  (MATH-500 / GSM8K / AIME 24 / AIME 26 / HMMT / MMLU / MMLU-Pro) vs. this pipeline's step-454 model 91.5 / 95.4 /
  52.9 / 51.2 / 27.7 / 82.9 / 71.6: equal within the intervals on math, and both close to SFT alone. The pipeline that
  ends with SFT keeps the letter format on MMLU (no-answer 0.6 / 3.2%) where this one does not (2.2 / 6.5%). Their
  GRPO-from-base stage alone reaches 85.7 / 95.1 / 26.9 / 18.5 / 12.3 / 78.9 / 58.2 with short responses.
- Base → SFT → GRPO as a whole: the SFT stage did almost all of the benchmark work (+16 to +35 points on math,
  +18/+21 on MMLU/MMLU-Pro); GRPO at step 454 adds a few points on math at the cost of a formatting habit on math
  multiple-choice. Step 976 might differ (the entropy drop and half the KL growth happen after step 454), but that
  checkpoint was lost.

---

## 6b. The two GRPO stages side by side (this run vs. the colleague's GRPO from base)

Colleague's numbers from `RESULTS_GRPO_SFT.md` (GRPO from base, 976 steps, 8,192-token cap, vs.
the base model); this run at step 454 vs. the SFT model. Steps differ where noted.

| | SFT → GRPO (this run, step 454) | GRPO from base (colleague, step 976) |
|---|---|---|
| Relative weight change, experts / attention | 0.043% | 0.09 / 0.10% |
| LM head | 0.017% | 0.027% |
| KL held-out math / MATH-500 / general | 0.008 / 0.013 / 0.003 | at step 454: 0.023 / 0.056 / 0.020; at 976: 0.045 / 0.138 / 0.036 |
| Expert choices changed, held-out math (router-weight part) | 3.2%, floor 2.3% (≤ 0.14%) | 6.4% (0.2%) |
| Update energy in top-10% math experts / rank corr. / Gini | 11% / +0.34 / 0.43 | 11.8% / +0.43 / 0.24 |
| Growth of the weight change | ~step^0.6–0.7, not saturating | ~step^0.7, not saturating |

Same picture from both starting points: GRPO changes the weights 10–20× less than SFT, leaves the LM head and the
router weights alone, drifts only on math text, and does not localize to math experts. From the SFT model it is
smaller still (KL 3–4× lower at the same step). The colleague's SFT-after-GRPO stage matches SFT-from-base on every
measure, and the first 10–20 SFT steps undo a third to a half of GRPO's KL on held-out and general text.

## 7. Summary of the GRPO stage (as facts, for your own write-up)

All "at step 454" comparisons are GRPO-on-SFT (vs. the SFT model) against SFT (vs. the base model) at the same
optimizer step; the SFT stage's final values (step 976) are in `RESULTS_SFT.md` §6.

1. **Behaviour.** One epoch of GRPO raises accuracy on new OpenR1 prompts from 0.475 to 0.598 (+12 points), with
   most of the gain in a jump around step 400 that is not explained by the prompt mix. It converts prompts from
   never-solved (40% → 28% of prompts) to always-solved (33% → 44%), leaves response length unchanged (~6.9k
   tokens; SFT had made responses 4–6× longer), halves the truncation rate, and lowers entropy by 15%, mostly after
   step 700.
2. **Output drift.** On probe text, GRPO's KL from its starting model at step 454 is 0.008 (held-out math), 0.013
   (MATH-500) and 0.003 (general text): 20–90× below SFT's at the same step, and where SFT was after ~10 steps. It is
   math-specific; SFT's drift was largest on general text.
3. **Routing.** GRPO changes ~1 expert choice in 100 above the noise floor on math text (3.2% vs. a 2.3% floor) and
   ~1 in 300 on general text; SFT changed 1 in 7. In both runs ≥ 95% of the routing change comes through the hidden
   states, not the router weights (GRPO: router weights alone 0.04–0.14%). Expert load is untouched by GRPO.
4. **Weights.** GRPO's relative weight change at step 454 is 0.043%, 16× below SFT's 0.69% at the same step and
   equal to SFT at step ~21. It grows as a power law (~step^0.6–0.7) without saturating; SFT's saturates by step ~200.
   Depth profile is the same shape in both (experts flat, router rising ~3× toward the last layers, late-layer
   attention k/o slightly emphasised); the LM head is the exception (SFT 0.66%, GRPO 0.017%, 39× less). Caveat: the
   learning rates differ by ~6–10× (standard practice for each method), which accounts for part of the magnitude gap
   but not for the shape or the LR-independent behavioural/drift contrasts.
5. **Experts.** Neither stage localizes its updates to math-specialized experts (top-10% math experts get 11% of the
   update energy in both; rank correlation +0.34/+0.35, driven by rarely-used general-text experts receiving less).
   GRPO's updates are more unequal across experts at the same step (Gini 0.43 vs. 0.20), matching SFT's inequality at
   the step where SFT had the same update magnitude (~21–46).
6. **Benchmarks** (section 6, step 454 vs. SFT step 976). Math: +0.2 (MATH-500), +1.2 (GSM8K), +2.9 (AIME 2024),
   +5.4 (AIME 2026), +1.3 (HMMT) points, each within its confidence interval; on the contests GRPO shortens responses
   13–14% and cuts truncation by a third, with pass@16 76.7 → 83.3% (AIME 2026) and 45.5 → 54.5% (HMMT). MMLU −1.4
   and MMLU-Pro −2.6 points (a real loss of score), caused by a higher no-answer rate on *math* multiple-choice
   questions (the model boxes the number instead of the letter); accuracy on the questions that get a letter is
   unchanged (84.9 → 84.7%, 76.9 → 76.6%), and non-quantitative subjects do not move, so it is a format habit, not
   forgetting.

Reading 1–5 together: on this MoE, GRPO after SFT behaves as "amplify" in every measurement (large accuracy gain,
tiny and domain-confined changes to predictions, routing and weights), and SFT as "replace" (large, non-domain-
specific changes). The two stages write to the same places in the network (same depth profiles, same expert
distribution) but with a ~10–20× difference in amplitude and with GRPO leaving the output head and the routing
alone.

## 8. Limitations to state

- The final checkpoint (step 976) was lost; the last analysable model is step 454 (47% of the epoch, after the main
  reward rise but before the late entropy drop and the second half of the KL growth). All checkpoint results are
  therefore lower bounds on the full stage's effect; the training curves cover the full run.
- The training reward is measured on 32 new prompts per step at temperature 1.0 with a 16k cap; it is an
  in-distribution number, not a benchmark.
- One run, one seed; GRPO's inherent step-to-step noise is ±0.09 in reward. Routing differences below ~2.5% are
  noise; GRPO's routing change sits only ~1 point above that floor.
- The KL logged during training is on the policy's own samples and includes a ~0.0012 nats/token train/inference
  mismatch floor; the probe-text KL (section 2) is the comparable quantity to the SFT stage, and its GRPO values
  at steps ≤ 46 are at the bf16 perturbation floor (0.001–0.002).
- Learning rates differ between the stages (SFT peak 1e-5 cosine, GRPO constant 1e-6), as is standard for each
  method; magnitude comparisons of weight change are "as practised", not LR-controlled.
- The GRPO-first run (base → GRPO) and the GRPO → SFT ordering of the proposal were not run; the comparison here is
  SFT (stage 1) vs. GRPO-on-SFT (stage 2), i.e. the two stages of the SFT → RL pipeline on the same model family and
  disjoint thirds of the same data. GPQA was not run (gated dataset).

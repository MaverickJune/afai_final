"""Training-curve figures of the SFT -> GRPO run (afai_env, CPU). Reads the per-step metrics extracted from the
job logs (experiments/sft_grpo_openr1math_idx3k0/train_metrics/train_metrics.csv) and writes PNGs + a table of
window means.

usage: python plot_grpo_train.py METRICS_CSV OUT_DIR
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
CKPT_STEPS = [1, 2, 5, 10, 21, 46, 98, 211, 454, 976]
SAVED = [1, 2, 5, 10, 21, 46, 98, 211, 454]          # step 976 was lost (OOM during the final save)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def smooth(y, w=25):
    s = pd.Series(y).rolling(w, center=True, min_periods=max(3, w // 3)).mean()
    return s.to_numpy()


def raw_and_smooth(ax, x, y, color, w=25, label=None):
    ax.plot(x, y, ".", ms=2.5, color=color, alpha=0.25, zorder=2)
    ax.plot(x, smooth(y, w), "-", lw=2.2, color=color, zorder=3, label=label)


def mark_ckpts(ax, lost_text=True):
    ymin, ymax = ax.get_ylim()
    for s in SAVED:
        ax.axvline(s, color=GRID, lw=0.8, zorder=1)
    ax.axvline(976, color=ORANGE, lw=1.0, ls=":", zorder=1)
    if lost_text:
        ax.text(976, ymax, "step 976\n(ckpt lost)", fontsize=7.5, color=ORANGE, ha="right", va="top")


def fig_reward(df, out):
    step = df["step"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    raw_and_smooth(ax, step, df["rollout/raw_reward"], BLUE, w=25)
    # 95% band from the binomial noise of 256 graded samples per step (std of a step mean ~ sqrt(p(1-p)/256) is
    # an underestimate since the 8 samples of a prompt are correlated; the empirical std of the step means is used).
    m = smooth(df["rollout/raw_reward"], 25)
    sd = pd.Series(df["rollout/raw_reward"]).rolling(25, center=True, min_periods=8).std().to_numpy() / np.sqrt(25)
    ax.fill_between(step, m - 1.96 * sd, m + 1.96 * sd, color=BLUE, alpha=0.15, lw=0, zorder=2)
    ax.axhline(0.608, color=MUTED, lw=1, ls="--")
    ax.text(5, 0.615, "reference R1 solutions earn reward on 60.8% of the prompts", fontsize=8, color=MUTED)
    ax.set_ylim(0.25, 0.8)
    ax.set_xlim(0, 990)
    ax.set_xlabel("GRPO step (32 new prompts × 8 samples each)")
    ax.set_ylabel("mean training reward (accuracy)")
    ax.set_title("Training reward of the SFT → GRPO run (25-step moving mean, ±95% band)")
    mark_ckpts(ax)
    fig.savefig(out / "fig9_grpo_reward.png")
    plt.close(fig)


def fig_lengths(df, out):
    step = df["step"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    ax = axes[0]
    raw_and_smooth(ax, step, df["rollout/response_len/mean"], BLUE, label="mean")
    raw_and_smooth(ax, step, df["rollout/response_len/median"], AQUA, label="median")
    ax.axhline(16384, color=ORANGE, lw=1, ls="--")
    ax.text(10, 16384 - 500, "max response length 16,384", fontsize=8, color=ORANGE, va="top")
    ax.set_ylim(0, 17500)
    ax.set_xlim(0, 990)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("response tokens")
    ax.set_title("Response length")
    ax.legend(loc="center right")
    mark_ckpts(ax, lost_text=False)
    ax = axes[1]
    raw_and_smooth(ax, step, 100 * df["rollout/truncated_ratio"], ORANGE)
    ax.set_ylim(0, 20)
    ax.set_xlim(0, 990)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("% of responses cut off at 16,384 tokens")
    ax.set_title("Truncated responses")
    mark_ckpts(ax, lost_text=False)
    fig.savefig(out / "fig10_grpo_lengths.png")
    plt.close(fig)


def fig_kl_entropy(df, out):
    step = df["step"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    ax = axes[0]
    raw_and_smooth(ax, step, df["train/kl_loss"], BLUE)
    ax.set_xlim(0, 990)
    ax.set_ylim(0, None)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("KL(policy ‖ SFT model), nats per token")
    ax.set_title("Drift from the SFT model on the model's own samples")
    ax.text(15, 0.0024, "noise floor ≈ 0.0012 (train/inference\nlog-prob mismatch, present at step 1)", fontsize=7.5, color=MUTED)
    mark_ckpts(ax, lost_text=False)
    ax = axes[1]
    raw_and_smooth(ax, step, df["train/entropy_loss"], AQUA)
    ax.set_xlim(0, 990)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("token entropy of the policy, nats")
    ax.set_title("Policy entropy on its own samples")
    mark_ckpts(ax, lost_text=False)
    fig.savefig(out / "fig11_grpo_kl_entropy.png")
    plt.close(fig)


def fig_zero_std(df, out):
    step = df["step"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    n0 = df["rollout/zero_std/count_0"]
    n1 = df["rollout/zero_std/count_1"]
    mixed = 32 - n0 - n1
    for y, c, lab in [(100 * n1 / 32, AQUA, "all 8 samples correct (solved, no gradient)"),
                      (100 * mixed / 32, BLUE, "mixed (the only prompts that give a gradient)"),
                      (100 * n0 / 32, ORANGE, "all 8 samples wrong (unsolved, no gradient)")]:
        ax.plot(step, smooth(y, 50), "-", lw=2.2, color=c, label=lab)
    ax.set_xlim(0, 990)
    ax.set_ylim(0, 60)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("% of the 32 prompts in the step (50-step moving mean)")
    ax.set_title("Which prompts carry a learning signal")
    ax.legend(loc="upper left", fontsize=8.5)
    mark_ckpts(ax, lost_text=False)
    fig.savefig(out / "fig12_grpo_prompt_outcomes.png")
    plt.close(fig)


def table(df, out):
    bins = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 300), (300, 400), (400, 500), (500, 600),
            (600, 700), (700, 800), (800, 900), (900, 976)]
    cols = {"rollout/raw_reward": "reward", "rollout/response_len/mean": "len_mean", "rollout/response_len/median": "len_median",
            "rollout/truncated_ratio": "truncated", "train/kl_loss": "kl_to_sft", "train/entropy_loss": "entropy",
            "train/grad_norm": "grad_norm", "rollout/zero_std/count_0": "all_wrong_of_32",
            "rollout/zero_std/count_1": "all_right_of_32", "perf/step_time": "step_seconds"}
    rows = []
    for a, b in bins:
        w = df[(df["step"] > a) & (df["step"] <= b)]
        rows.append({"steps": f"{a + 1}-{b}", **{v: w[k].mean() for k, v in cols.items()}})
    t = pd.DataFrame(rows)
    t.to_csv(out / "grpo_train_windows.csv", index=False, float_format="%.4g")
    # values around each checkpoint step (±25 steps), for the cross-checkpoint analyses
    rows = []
    for s in CKPT_STEPS:
        w = df[(df["step"] >= s - 25) & (df["step"] <= s + 25)]
        rows.append({"ckpt_step": s, "saved": s in SAVED, **{v: w[k].mean() for k, v in cols.items() if v != "step_seconds"}})
    pd.DataFrame(rows).to_csv(out / "grpo_train_at_ckpts.csv", index=False, float_format="%.4g")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


def main():
    csv_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    df["step"] = df["id"] + 1          # rollout id i -> optimizer step i+1 (checkpoint step_NNNNN numbering)
    df = df.sort_values("step")
    fig_reward(df, out)
    fig_lengths(df, out)
    fig_kl_entropy(df, out)
    fig_zero_std(df, out)
    table(df, csv_path.parent)
    print("figures ->", out)


if __name__ == "__main__":
    main()

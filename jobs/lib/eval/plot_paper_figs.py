"""Paper figures with all four runs on shared axes, as separate (a)/(b) panels for a LaTeX subfigure environment.

  fig_routing_a.png    expert-choice (routing) change vs. step, every run, held-out math and general text
  fig_routing_b.png    per-expert weight change at the final step: all 6,144 experts ranked, every run with a per-expert table
  fig_affinity_a.png   math affinity vs. expert update size, one scatter panel per run (binned means on top)
  fig_affinity_b.png   the binned means of all runs on one axis

Inputs: experiments/eval/results/probe/<run>/routing.csv (all runs) and the per-expert tables
specialization_<run>_experts.csv.gz, looked up in experiments/eval/raw/<run>/ and experiments/eval/results/specialization/.
Runs without a per-expert table are skipped in the per-expert panels (printed).

usage: python plot_paper_figs.py RESULTS_DIR OUT_DIR        (afai_env, CPU)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a63d2"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
STEPS = [1, 2, 5, 10, 21, 46, 98, 211, 454, 976]

# (result folder, legend label, colour, linestyle). Each run is measured against the model its stage started from;
# the last entry is the RL-first pipeline measured from the base model across both stages.
RUNS = [
    ("sft", "SFT (vs base)", BLUE, "-"),
    ("sft_grpo", "SFT → GRPO (vs SFT final; to step 454)", PURPLE, "-"),
    ("grpo", "GRPO (vs base)", ORANGE, "-"),
    ("grpo_sft", "GRPO → SFT (vs GRPO final)", AQUA, "-"),
    ("grpo_sft_vs_Qwen3-30B-A3B-Base", "GRPO → SFT total (vs base)", AQUA, "--"),
]
SHORT = {"sft": "SFT", "sft_grpo": "SFT → GRPO", "grpo": "GRPO", "grpo_sft": "GRPO → SFT",
         "grpo_sft_vs_Qwen3-30B-A3B-Base": "GRPO → SFT total"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def step_of(label):
    return int(label.rsplit("_", 1)[1])


def log_x(ax):
    ax.set_xscale("log")
    ax.set_xticks(STEPS, [str(s) for s in STEPS])
    ax.set_xlim(0.8, 1400)
    ax.set_xlabel("training step of the stage (log scale)")


def experts_table(res, run):
    for p in (res.parent / "raw" / run / f"specialization_{run}_experts.csv.gz",
              res / "specialization" / f"specialization_{run}_experts.csv.gz"):
        if p.exists():
            return pd.read_csv(p)
    return None


# ------------------------------------------------------------------------------------------ figure 1 (a): routing
def fig_routing(res, out):
    probes = [("openr1_heldout", "Held-out OpenR1 math"), ("general", "General text (MMLU)")]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    for ax, (probe, title) in zip(axes, probes):
        floor = 0.0   # step-1 value of the runs without LR warm-up (GRPO): a 1e-7 update already flips near-ties
        for run, label, c, ls in RUNS:
            p = res / f"probe/{run}/routing.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            d["step"] = d["ckpt"].map(step_of)
            g = d[d["probe"] == probe].groupby("step")["overlap_total"].mean().sort_index()
            y = 100 * (1 - g)
            ax.plot(y.index, y.values, ls, marker="o", ms=3.5, lw=1.8, color=c, label=label)
            if run in ("sft_grpo", "grpo"):
                floor = max(floor, y.iloc[0])
        if floor > 0:
            ax.axhspan(0, floor, color="#f0efec", zorder=0)
            ax.text(1.0, floor * 0.45, f"near-tie noise floor (~{floor:.1f}%)", fontsize=8, color=MUTED)
        log_x(ax)
        ax.set_title(title)
    axes[0].set_ylabel("top-8 expert choices changed, % of tokens×layers")
    axes[0].set_ylim(0, None)
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.savefig(out / "fig_routing_a.png")
    plt.close(fig)
    print("fig_routing_a written")


# ------------------------------------------------------------------------------- figure 1 (b): per-expert change
def fig_experts_ranked(res, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    any_run = False
    for run, label, c, ls in RUNS:
        ex = experts_table(res, run)
        if ex is None:
            print(f"fig_routing_b: no per-expert table for {run}, skipped")
            continue
        last = max(ex["ckpt"].unique(), key=step_of)
        d = ex[ex["ckpt"] == last]
        rel = np.sort(100 * d["rel"].to_numpy())[::-1]
        rel = rel[rel > 0]
        x = 100 * np.arange(1, len(rel) + 1) / len(rel)
        ax.plot(x, rel, ls, lw=2, color=c, label=f"{SHORT[run]}, step {step_of(last)}")
        med = np.median(rel)
        ax.axhline(med, color=c, lw=0.8, ls=":", alpha=0.7)
        print(f"fig_routing_b: {run} step {step_of(last)}: {len(rel)} experts, median {med:.3g}%, "
              f"p10/p90 {np.percentile(rel, 10):.3g}/{np.percentile(rel, 90):.3g}%, max/median {rel.max() / med:.2f}")
        any_run = True
    if not any_run:
        plt.close(fig)
        return print("fig_routing_b skipped")
    ax.set_yscale("log")
    ax.set_xlim(0, 100)
    ax.set_xlabel("experts ranked by update size, % of the 6,144 experts (48 layers × 128)")
    ax.set_ylabel("relative weight change of the expert\n‖ΔW‖/‖W‖, % (log scale)")
    ax.set_title("Per-expert weight change at the final step")
    ax.legend(fontsize=8, loc="lower left")
    ax.text(0.99, 0.97, "dotted: median expert of the run", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=MUTED)
    fig.savefig(out / "fig_routing_b.png")
    plt.close(fig)
    print("fig_routing_b written")


# ------------------------------------------------------------------------- figure 2: math affinity vs. update size
def binned(d, nbins=20):
    bins = np.quantile(d["affinity"], np.linspace(0, 1, nbins + 1))
    d = d.assign(bin=pd.cut(d["affinity"], bins, include_lowest=True, duplicates="drop"))
    return d.groupby("bin", observed=True).agg(x=("affinity", "mean"), y=("rel_norm", "mean"))


def load_affinity(res):
    runs = []
    for run, label, c, ls in RUNS:
        if ls != "-":
            continue   # the "total vs base" view duplicates GRPO -> SFT's experts; keep the four stages
        ex = experts_table(res, run)
        if ex is None:
            print(f"fig_affinity: no per-expert table for {run}, skipped")
            continue
        last = max(ex["ckpt"].unique(), key=step_of)
        d = ex[ex["ckpt"] == last].copy()
        d["rel_norm"] = d["rel"] / d.groupby("layer")["rel"].transform("median")
        runs.append((run, label, c, step_of(last), d))
    return runs


def fig_affinity_scatter(runs, out):
    if not runs:
        return print("fig_affinity_a skipped")
    n = len(runs)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), sharex=True, sharey=True, squeeze=False)
    xlo = min(d["affinity"].quantile(0.002) for *_, d in runs) - 0.5
    xhi = max(d["affinity"].quantile(0.998) for *_, d in runs) + 0.5
    yhi = max(d["rel_norm"].quantile(0.999) for *_, d in runs) * 1.05
    for ax, (run, label, c, step, d) in zip(axes.flat, runs):
        ax.scatter(d["affinity"], d["rel_norm"], s=5, color=c, alpha=0.22, linewidths=0, rasterized=True)
        b = binned(d)
        ax.plot(b["x"], b["y"], "-o", lw=2, ms=4.5, color=INK, mec="white", mew=1)
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        rho = d[["affinity", "rel_norm"]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"{SHORT[run]}, step {step}")
        ax.text(0.02, 0.96, f"Spearman ρ = {rho:+.2f} (all experts)", transform=ax.transAxes, va="top", fontsize=8.5,
                color=INK2)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(0, yhi)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("math affinity of the expert in the stage's reference model\n(log share on math − log share on general text)")
    for ax in axes[:, 0]:
        ax.set_ylabel("expert update size / layer median")
    fig.text(0.5, 1.0, "Black: mean of each 5% affinity bin. Dashed: no preference (y = 1), affinity 0.",
             ha="center", va="bottom", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig_affinity_a.png")
    plt.close(fig)
    print("fig_affinity_a written")


def fig_affinity_binned(runs, out):
    if not runs:
        return print("fig_affinity_b skipped")
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for run, label, c, step, d in runs:
        b = binned(d)
        ax.plot(b["x"], b["y"], "-o", lw=2, ms=4.5, color=c, mec="white", mew=1, label=f"{SHORT[run]}, step {step}")
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_xlabel("math affinity of the expert (mean of each 5% bin)")
    ax.set_ylabel("expert update size / layer median\n(mean of the bin)")
    ax.set_title("Update size vs. math affinity")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(out / "fig_affinity_b.png")
    plt.close(fig)
    print("fig_affinity_b written")


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_routing(res, out)
    fig_experts_ranked(res, out)
    runs = load_affinity(res)
    fig_affinity_scatter(runs, out)
    fig_affinity_binned(runs, out)


if __name__ == "__main__":
    main()

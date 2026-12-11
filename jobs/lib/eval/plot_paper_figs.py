"""Paper figures with all four runs on shared axes, as separate (a)/(b) panels for a LaTeX subfigure environment.

  fig1_routing_{a,b}.png   expert-choice (routing) change vs. step; (a) base -> SFT -> GRPO, (b) base -> GRPO -> SFT
  fig2_depth_{a,b}.png     weight change by depth and module (experts / attention / router) at the final step; same split
  figA1_kl_{a,b}.png       appendix: KL to the stage's starting model on the three probe texts vs. step
  figA2_experts_{a,b}.png  appendix: Gini of update energy over experts and share in the top-10% math experts vs. step
  figS_experts_ranked_{a,b}.png, fig3_affinity_{a,b}.png: per-expert figures; need specialization_<run>_experts.csv.gz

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


# One panel per pipeline: (a) base -> SFT -> GRPO, (b) base -> GRPO -> SFT. Each panel shows the two stages of the
# pipeline, each measured against the model it started from.
PIPELINES = [
    ("a", "base → SFT → GRPO", [("sft", "stage 1: SFT (vs base)", BLUE),
                                ("sft_grpo", "stage 2: GRPO (vs SFT final; to step 454)", PURPLE)]),
    ("b", "base → GRPO → SFT", [("grpo", "stage 1: GRPO (vs base)", ORANGE),
                                ("grpo_sft", "stage 2: SFT (vs GRPO final)", AQUA)]),
]
PROBES = [("openr1_heldout", "held-out math", "-", "o"), ("general", "general text", "--", "s")]


def routing_curve(res, run, probe):
    p = res / f"probe/{run}/routing.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d["step"] = d["ckpt"].map(step_of)
    g = d[d["probe"] == probe].groupby("step")["overlap_total"].mean().sort_index()
    return 100 * (1 - g)


# ------------------------------------------------------------------------------------ figure 1: routing change
def fig_routing(res, out):
    # shared y-limit across the two panels
    ymax = 0
    for _, _, stages in PIPELINES:
        for run, _, _ in stages:
            for probe, *_ in PROBES:
                y = routing_curve(res, run, probe)
                if y is not None:
                    ymax = max(ymax, y.max())
    for tag, title, stages in PIPELINES:
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        # Detection limit of the measure, the same for every stage: two models that differ by a 1e-7 update (GRPO step 1,
        # no warm-up) already disagree on ~2.3-2.5% of expert choices on math text (near-tied router scores). One
        # common band for both panels.
        floor = 2.5
        for run, label, c in stages:
            for probe, pname, ls, mk in PROBES:
                y = routing_curve(res, run, probe)
                if y is None:
                    print(f"fig1_routing_{tag}: no routing data for {run}")
                    continue
                ax.plot(y.index, y.values, ls, marker=mk, ms=3.5, lw=1.8, color=c, label=f"{label}, {pname}")
        if floor > 0:
            ax.axhspan(0, floor, color="#f0efec", zorder=0)
            ax.text(1300, floor * 0.12, f"noise floor of the measure (~{floor:.1f}% on math, ~1.3% on general text)", fontsize=8, color=MUTED,
                    ha="right", va="bottom")
        log_x(ax)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_ylabel("top-8 expert choices changed, %")
        ax.set_title(f"Routing change: {title}")
        ax.legend(fontsize=7.5, loc="upper left")
        fig.savefig(out / f"fig1_routing_{tag}.png")
        plt.close(fig)
        print(f"fig1_routing_{tag} written")


# --------------------------------------------------------------------------- figure 2: per-expert weight change
def fig_experts_ranked(res, out):
    curves = {}
    for _, _, stages in PIPELINES:
        for run, label, c in stages:
            ex = experts_table(res, run)
            if ex is None:
                print(f"fig2_experts: no per-expert table for {run} (specialization_{run}_experts.csv.gz), skipped")
                continue
            last = max(ex["ckpt"].unique(), key=step_of)
            rel = np.sort(100 * ex.loc[ex["ckpt"] == last, "rel"].to_numpy())[::-1]
            curves[run] = (rel[rel > 0], step_of(last))
    if not curves:
        return print("fig2_experts skipped: no per-expert tables")
    lo = min(np.percentile(r, 0.5) for r, _ in curves.values()) * 0.5
    hi = max(r.max() for r, _ in curves.values()) * 1.5
    for tag, title, stages in PIPELINES:
        if not any(run in curves for run, *_ in stages):
            print(f"fig2_experts_{tag} skipped: no per-expert tables for {title}")
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        for run, label, c in stages:
            if run not in curves:
                continue
            rel, step = curves[run]
            x = 100 * np.arange(1, len(rel) + 1) / len(rel)
            ax.plot(x, rel, "-", lw=2, color=c, label=f"{label.split(' (')[0]}, step {step}")
            med = np.median(rel)
            ax.axhline(med, color=c, lw=0.8, ls=":", alpha=0.8)
            print(f"fig2_experts_{tag}: {run} step {step}: {len(rel)} experts, median {med:.3g}%, "
                  f"p10/p90 {np.percentile(rel, 10):.3g}/{np.percentile(rel, 90):.3g}%, max/median {rel.max() / med:.2f}")
        ax.set_yscale("log")
        ax.set_xlim(0, 100)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("experts ranked by update size, % of the 6,144 experts (48 layers × 128)")
        ax.set_ylabel("relative weight change of the expert\n‖ΔW‖/‖W‖, % (log scale)")
        ax.set_title(f"Per-expert weight change: {title}")
        ax.legend(fontsize=8, loc="lower left")
        ax.text(0.99, 0.97, "dotted: median expert of the stage", transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=MUTED)
        fig.savefig(out / f"figS_experts_ranked_{tag}.png")
        plt.close(fig)
        print(f"figS_experts_ranked_{tag} written")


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
    fig.savefig(out / "fig3_affinity_a.png")
    plt.close(fig)
    print("fig3_affinity_a written")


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
    fig.savefig(out / "fig3_affinity_b.png")
    plt.close(fig)
    print("fig3_affinity_b written")

# ------------------------------------------------------------- figure 2: weight change by depth and module (final step)
MODULE_GROUPS = [("experts", lambda m: m.str.startswith("experts"), "-", "o"),
                 ("attention (q,k,v,o)", lambda m: m.isin(["q_proj", "k_proj", "v_proj", "o_proj"]), "--", "s"),
                 ("router", lambda m: m == "router", ":", "^")]


def wrel(d):
    """numel-weighted RMS of the per-module relative change (one number for a group of modules)."""
    return float(np.sqrt((d["rel"] ** 2 * d["numel"]).sum() / d["numel"].sum()))


def param_table(res, run):
    p = res / f"param_diff/{run}/param_diff_modules.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d["step"] = d["ckpt"].map(step_of)
    return d


def fig_depth(res, out):
    lo, hi = np.inf, 0
    panels = []
    for tag, title, stages in PIPELINES:
        rows = []
        for run, label, c in stages:
            d = param_table(res, run)
            if d is None:
                print(f"fig2_depth_{tag}: no param_diff for {run}")
                continue
            d = d[(d["step"] == d["step"].max()) & (d["layer"] >= 0)]
            step = int(d["step"].iloc[0])
            for gname, sel, ls, mk in MODULE_GROUPS:
                y = d[sel(d["module"])].groupby("layer").apply(wrel) * 100
                rows.append((label.split(" (")[0] + f", step {step}", gname, c, ls, mk, y))
                lo, hi = min(lo, y.min()), max(hi, y.max())
                print(f"fig2_depth_{tag}: {run} {gname}: mean over layers {y.mean():.3g}%, "
                      f"layers 0-11 {y.loc[:11].mean():.3g}%, layers 36-47 {y.loc[36:].mean():.3g}%")
        panels.append((tag, title, rows))
    for tag, title, rows in panels:
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        for label, gname, c, ls, mk, y in rows:
            ax.plot(y.index, y.values, ls, marker=mk, ms=3, lw=1.7, color=c, label=f"{label}: {gname}")
        ax.set_yscale("log")
        ax.set_ylim(lo * 0.7, hi * 1.6)
        ax.set_xlim(-1, 48)
        ax.set_xlabel("layer")
        ax.set_ylabel("relative weight change ‖ΔW‖/‖W‖, % (log scale)")
        ax.set_title(f"Weight change by depth and module: {title}")
        ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        fig.savefig(out / f"fig2_depth_{tag}.png")
        plt.close(fig)
        print(f"fig2_depth_{tag} written")


# ------------------------------------------------------------------------ appendix figure A1: output drift (KL)
KL_PROBES = [("openr1_heldout", "held-out math", "-", "o"), ("math500", "MATH-500", "--", "s"),
             ("general", "general text", ":", "^")]


def fig_kl(res, out):
    lo, hi = np.inf, 0
    panels = []
    for tag, title, stages in PIPELINES:
        rows = []
        for run, label, c in stages:
            p = res / f"probe/{run}/kl.csv"
            if not p.exists():
                print(f"figA1_kl_{tag}: no kl.csv for {run}")
                continue
            d = pd.read_csv(p)
            d["step"] = d["ckpt"].map(step_of)
            for probe, pname, ls, mk in KL_PROBES:
                y = d[d["probe"] == probe].groupby("step")["kl_ref_ckpt_token_mean"].mean().sort_index()
                rows.append((label, pname, c, ls, mk, y))
                lo, hi = min(lo, y[y > 0].min()), max(hi, y.max())
        panels.append((tag, title, rows))
    for tag, title, rows in panels:
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 3.9))
        for label, pname, c, ls, mk, y in rows:
            ax.plot(y.index, y.values, ls, marker=mk, ms=3.5, lw=1.7, color=c, label=f"{label}, {pname}")
        ax.set_yscale("log")
        ax.set_ylim(lo * 0.7, hi * 1.6)
        log_x(ax)
        ax.set_ylabel("KL(starting model ‖ checkpoint), nats/token (log)")
        ax.set_title(f"Output drift on probe text: {title}")
        ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
        fig.savefig(out / f"figA1_kl_{tag}.png")
        plt.close(fig)
        print(f"figA1_kl_{tag} written")


# ----------------------------------------------------- appendix figure A2: expert concentration of the updates
def fig_expert_stats(res, out):
    for tag, title, stages in PIPELINES:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        any_run = False
        for run, label, c in stages:
            p = res / f"specialization/specialization_{run}.csv"
            if not p.exists():
                print(f"figA2_experts_{tag}: no specialization csv for {run}")
                continue
            d = pd.read_csv(p)
            d["step"] = d["ckpt"].map(step_of)
            g = d.groupby("step")[["gini", "top10_share", "spearman"]].mean()
            g = g[g.index >= 5]   # earlier steps: updates of ~1e-7 per weight, pure noise
            axes[0].plot(g.index, g["gini"], "-", marker="o", ms=4, lw=1.8, color=c, label=label)
            axes[1].plot(g.index, 100 * g["top10_share"], "-", marker="o", ms=4, lw=1.8, color=c, label=label)
            any_run = True
            print(f"figA2_experts_{tag}: {run} final: gini {g['gini'].iloc[-1]:.3f}, top10 {100 * g['top10_share'].iloc[-1]:.1f}%, "
                  f"spearman {g['spearman'].iloc[-1]:+.2f}")
        if not any_run:
            plt.close(fig)
            continue
        axes[0].set_ylabel("Gini of update energy over the 128 experts")
        axes[0].set_title("Inequality across experts")
        axes[0].set_ylim(0, None)
        axes[1].axhline(10, color=MUTED, ls="--", lw=1)
        axes[1].text(5, 10.1, "no preference (10%)", fontsize=8, color=MUTED, va="bottom")
        axes[1].set_ylabel("update energy in the top-10% math experts, %")
        axes[1].set_title("Share going to math-specialised experts")
        for ax in axes:
            log_x(ax)
            ax.legend(fontsize=8)
        fig.suptitle(f"Expert concentration of the updates: {title}", fontweight="bold", fontsize=11, y=1.02)
        fig.savefig(out / f"figA2_experts_{tag}.png")
        plt.close(fig)
        print(f"figA2_experts_{tag} written")


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_routing(res, out)
    fig_depth(res, out)
    fig_kl(res, out)
    fig_expert_stats(res, out)
    fig_experts_ranked(res, out)
    runs = load_affinity(res)
    fig_affinity_scatter(runs, out)
    fig_affinity_binned(runs, out)


if __name__ == "__main__":
    main()

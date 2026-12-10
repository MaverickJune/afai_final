"""Figures comparing the SFT stage (ref = base) with the SFT -> GRPO stage (ref = SFT step 976) from the CSVs in
experiments/eval/results/ (afai_env, CPU). Each figure is skipped if its inputs do not exist yet, so the script can
be re-run as the eval jobs finish.

usage: python plot_grpo_results.py RESULTS_DIR OUT_DIR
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
PROBES = [("openr1_heldout", "Held-out OpenR1 math", BLUE), ("math500", "MATH-500", ORANGE),
          ("general", "General text (MMLU)", AQUA)]
RUNS = [("sft", "SFT (vs. base)", ORANGE, "-"), ("sft_grpo", "GRPO on SFT (vs. SFT step 976)", BLUE, "-")]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def step_of(label):
    return int(label.rsplit("_", 1)[1])


def log_x(ax, label="optimizer step (log scale)"):
    ax.set_xscale("log")
    ax.set_xticks(STEPS, [str(s) for s in STEPS])
    ax.set_xlim(0.8, 1400)
    ax.set_xlabel(label)


def wrel(d):
    """numel-weighted RMS of the per-module relative change."""
    return np.sqrt((d["rel"] ** 2 * d["numel"]).sum() / d["numel"].sum())


MODULE_GROUPS = {
    "experts": lambda m: m.str.startswith("experts"),
    "attention": lambda m: m.isin(["q_proj", "k_proj", "v_proj", "o_proj"]),
    "router": lambda m: m == "router",
    "lm_head": lambda m: m == "lm_head",
}


def fig_param_change(res, out):
    paths = {k: res / f"param_diff/{k}/param_diff_modules.csv" for k, *_ in RUNS}
    if not all(p.exists() for p in paths.values()):
        return print("skip fig13: param_diff missing")
    dfs = {}
    for k, p in paths.items():
        d = pd.read_csv(p)
        d["step"] = d["ckpt"].map(step_of)
        dfs[k] = d
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    # (a) growth over steps, log-log, experts / attention / router
    ax = axes[0]
    styles = {"experts": ("-", "o"), "attention": ("--", "s"), "router": (":", "^")}
    for k, name, c, _ in RUNS:
        d = dfs[k]
        for g, (ls, mk) in styles.items():
            sel = d[MODULE_GROUPS[g](d["module"])]
            y = sel.groupby("step").apply(wrel) * 100
            y = y[y > 0]
            ax.plot(y.index, y.values, ls, marker=mk, ms=4, lw=1.8, color=c, label=f"{name.split(' (')[0]}: {g}")
    ax.set_yscale("log")
    log_x(ax)
    ax.set_ylabel("relative weight change ‖ΔW‖/‖W‖, % (log)")
    ax.set_title("Weight change over training")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)
    # (b, c) per-layer profile at step 454, experts / attention / router
    for ax, (k, name, c, _) in zip(axes[1:], RUNS):
        d = dfs[k]
        d = d[(d["step"] == 454) & (d["layer"] >= 0)]
        for g, col in [("experts", c), ("attention", INK2), ("router", PURPLE)]:
            sel = d[MODULE_GROUPS[g](d["module"])]
            y = sel.groupby("layer").apply(wrel) * 100
            ax.plot(y.index, y.values, "-", lw=1.8, color=col, label=g)
        ax.set_xlabel("layer")
        ax.set_ylim(0, None)
        ax.set_title(f"{name.split(' (')[0]}, step 454: change by layer")
        ax.legend(fontsize=8, loc="upper left")
    axes[1].set_ylabel("relative weight change, %")
    fig.savefig(out / "fig13_param_change_sft_vs_grpo.png")
    plt.close(fig)
    print("fig13 written")


def fig_kl_routing(res, out):
    kls = {k: res / f"probe/{k}/kl.csv" for k, *_ in RUNS}
    rts = {k: res / f"probe/{k}/routing.csv" for k, *_ in RUNS}
    if not all(p.exists() for p in list(kls.values()) + list(rts.values())):
        return print("skip fig14: probe results missing")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    for k, name, c, _ in RUNS:
        d = pd.read_csv(kls[k])
        d["step"] = d["ckpt"].map(step_of)
        for key, pname, pc in PROBES:
            s = d[d["probe"] == key].sort_values("step")
            ls = "-" if k == "sft" else "--"
            ax.plot(s["step"], s["kl_ref_ckpt_token_mean"], ls, marker="o", ms=4, lw=1.8, color=pc,
                    label=f"{pname} ({'SFT' if k == 'sft' else 'GRPO'})")
    ax.set_yscale("log")
    log_x(ax)
    ax.set_ylabel("KL(reference ‖ checkpoint), nats/token (log)")
    ax.set_title("Output drift on probe text: SFT (solid) vs. GRPO (dashed)")
    ax.set_ylim(5e-4, 0.6)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax = axes[1]
    for k, name, c, _ in RUNS:
        d = pd.read_csv(rts[k])
        d["step"] = d["ckpt"].map(step_of)
        g = d.groupby(["probe", "step"])[["overlap_total", "overlap_inputs", "overlap_router"]].mean().reset_index()
        for key, pname, pc in PROBES:
            s = g[g["probe"] == key].sort_values("step")
            ls = "-" if k == "sft" else "--"
            ax.plot(s["step"], 100 * (1 - s["overlap_total"]), ls, marker="o", ms=4, lw=1.8, color=pc)
    ax.axhspan(0, 2.6, color="#f0efec", zorder=0)
    ax.text(1.0, 1.0, "near-tie noise floor (~2.5%)", fontsize=8, color=MUTED)
    log_x(ax)
    ax.set_ylim(0, None)
    ax.set_ylabel("expert choices changed, %")
    ax.set_title("Routing drift: SFT (solid) vs. GRPO (dashed)")
    fig.savefig(out / "fig14_kl_routing_sft_vs_grpo.png")
    plt.close(fig)
    print("fig14 written")


def fig_specialization(res, out):
    paths = {k: res / f"specialization/specialization_{k}.csv" for k, *_ in RUNS}
    if not all(p.exists() for p in paths.values()):
        return print("skip fig15: specialization missing")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.9))
    for k, name, c, _ in RUNS:
        d = pd.read_csv(paths[k])
        d["step"] = d["ckpt"].map(step_of)
        g = d.groupby("step").mean(numeric_only=True)
        g = g[g.index >= 5]
        for ax, col, lab in [(axes[0], "spearman", "rank corr(math affinity, update size)"),
                             (axes[1], "top10_share", "share of update energy in top-10% math experts"),
                             (axes[2], "gini", "Gini of update energy over the 128 experts")]:
            if col in g:
                ax.plot(g.index, g[col], "-", marker="o", ms=5, lw=1.8, color=c, label=name)
                ax.set_ylabel(lab)
    axes[1].axhline(0.10, color=MUTED, ls="--", lw=1)
    axes[1].text(5, 0.1005, "no preference (10%)", fontsize=8, color=MUTED)
    for ax in axes:
        log_x(ax)
        ax.legend(fontsize=8)
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0.09, None)
    axes[2].set_ylim(0, None)
    axes[0].set_title("Localized to math experts?")
    axes[1].set_title("Energy in top-10% math experts")
    axes[2].set_title("Inequality across experts")
    fig.savefig(out / "fig15_specialization_sft_vs_grpo.png")
    plt.close(fig)
    print("fig15 written")


def fig_bench(res, out):
    """Accuracy of the five models (base, the two pipelines' stages) and the no-answer rate. The RL-first pipeline's
    numbers (base -> GRPO, GRPO -> SFT) come from the colleague's write-up, transcribed in results/teammate/."""
    import json
    benches = [("math500", "MATH-500"), ("gsm8k", "GSM8K"), ("aime24", "AIME 2024"), ("aime26", "AIME 2026"),
               ("hmmt_feb26", "HMMT Feb 2026"), ("mmlu", "MMLU"), ("mmlu_pro", "MMLU-Pro")]
    vals = {}   # (run, bench) -> dict(accuracy %, no_answer %)
    for run, d in [("base", res / "base"), ("sft", res / "sft_final"), ("sft_grpo", res / "sft_grpo_final")]:
        for key, _ in benches:
            p = d / f"{key}.summary.json"
            if p.exists():
                j = json.load(open(p))
                vals[(run, key)] = {"accuracy": 100 * j["accuracy"], "no_answer": 100 * j["no_answer_rate"]}
    tm = res / "teammate/bench_summary.csv"
    if tm.exists():
        t = pd.read_csv(tm, comment="#")
        for _, r in t.iterrows():
            vals[(r["run"], r["bench"])] = {"accuracy": r["accuracy"], "no_answer": r["no_answer_rate"]}
    if not any(k[0] == "sft_grpo" for k in vals):
        return print("skip fig16: no GRPO benchmarks yet")
    series = [("base", "Base", MUTED), ("sft", "SFT", ORANGE), ("sft_grpo", "SFT → GRPO (step 454)", BLUE),
              ("grpo", "GRPO (colleague)", "#f2b68a"), ("grpo_sft", "GRPO → SFT (colleague)", "#9dc3ee")]
    series = [s_ for s_ in series if any(k[0] == s_[0] for k in vals)]
    names = [n.replace(" ", "\n", 1) if n.startswith(("AIME", "HMMT")) else n.replace("-", "-\n") for _, n in benches]
    x = np.arange(len(benches))
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), gridspec_kw={"height_ratios": [1.6, 1]})
    ax = axes[0]
    n = len(series)
    w = 0.8 / n
    for i, (run, lab, c) in enumerate(series):
        ys = [vals.get((run, k), {}).get("accuracy", np.nan) for k, _ in benches]
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, ys, w, color=c, label=lab)
        for xi, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(xi, y + 1, f"{y:.0f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("accuracy, % (avg@n)")
    ax.set_ylim(0, 108)
    ax.set_title("Accuracy: base, the SFT → GRPO pipeline (this report) and the GRPO → SFT pipeline (colleague)")
    ax.legend(fontsize=8, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    # (b) responses without a boxed answer (counted as wrong)
    ax = axes[1]
    series_b = [s_ for s_ in series if s_[0] != "base"]
    n = len(series_b)
    w = 0.8 / n
    for i, (run, lab, c) in enumerate(series_b):
        ys = [vals.get((run, k), {}).get("no_answer", np.nan) for k, _ in benches]
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, ys, w, color=c, label=lab)
        for xi, y in zip(xs, ys):
            if not np.isnan(y):
                ax.text(xi, y + 0.4, f"{y:.1f}", ha="center", fontsize=6, color=INK2)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("no boxed answer, %")
    ax.set_ylim(0, None)
    ax.set_title("No-answer rate (counted as wrong)")
    ax.legend(fontsize=8, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.subplots_adjust(hspace=0.55)
    fig.savefig(out / "fig16_benchmarks_sft_vs_grpo.png")
    plt.close(fig)
    print("fig16 written")


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_param_change(res, out)
    fig_kl_routing(res, out)
    fig_specialization(res, out)
    fig_bench(res, out)


if __name__ == "__main__":
    main()

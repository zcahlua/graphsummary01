"""基于 E1-E4 真实输出生成论文候选图表 (Figure 1-9, PDF+PNG) 与完整统计汇总 JSON。"""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PAPER_FIG = OUT / "paper_figures"


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig, name):
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(PAPER_FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PAPER_FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figures():
    # Figure 1: Minimum Communication Cost versus Perturbation Amplitude
    e1_bits = read_csv(OUT / "e1/min_bits.csv")
    e1_mini = read_csv(OUT / "e1/minimax.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    amps = [1, 3, 10, 30]
    for g, d, ls in [("P3", 8, "-"), ("P3", 16, "--"), ("K3", 8, "-."), ("K3", 16, ":")]:
        ys = []
        for a in amps:
            row = next(r for r in e1_bits if r["graph"] == g and int(r["d"]) == d
                       and int(r["amplitude"]) == a and r["mode"] == "shared" and r["tolerance"] == "0.01")
            ys.append(int(row["min_bits"]))
        ax1.plot(amps, ys, marker="o", linestyle=ls, label=f"{g}, d={d} (shared=indep)")
    ax1.set(title="(a) Min Bits for <=1% Error", xlabel="Perturbation Amplitude (%)",
            ylabel="Minimum Bits per Block", yticks=[0, 1, 2])
    ax1.set_xticks(amps)
    ax1.grid(alpha=0.2)
    ax1.legend(fontsize=8)

    for g, d, col in [("P3", 8, "#1f77b4"), ("P3", 16, "#ff7f0e"), ("K3", 8, "#2ca02c"), ("K3", 16, "#d62728")]:
        ys = []
        for a in amps:
            row = next(r for r in e1_mini if r["graph"] == g and int(r["d"]) == d
                       and int(r["amplitude"]) == a and r["mode"] == "shared" and int(r["bits"]) == 1)
            ys.append(max(float(row["error"]) * 100, 1e-5))
        ax2.plot(amps, ys, marker="s", color=col, label=f"{g}, d={d} (1 bit)")
    ax2.axhline(1.0, color="gray", linestyle="--", label="1% threshold")
    ax2.set_yscale("log")
    ax2.set_xticks(amps)
    ax2.set(title="(b) 1-Bit Minimax Relative Error", xlabel="Perturbation Amplitude (%)",
            ylabel="Minimax Relative Error (%) [log]")
    ax2.grid(alpha=0.2)
    ax2.legend(fontsize=8)
    fig.suptitle("Figure 1: Minimum Communication Cost versus Perturbation Amplitude (E1 Exact)")
    save_fig(fig, "Figure_1_Minimum_Communication_Cost_vs_Perturbation_Amplitude")

    # Figure 2: Topology-dependent Relative Error
    e2_sum = read_csv(OUT / "e2/summary.csv")
    graphs = ["P3", "K3", "C4", "C5", "C7", "K33", "prism", "triangle_leaves"]
    ds = [10, 20, 40, 80]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, ch, title in [(axes[0], "one", "(a) One Block Changed (mixed)"),
                          (axes[1], "both", "(b) Both Blocks Changed (mixed)")]:
        for g in graphs:
            ys = [float(next(r for r in e2_sum if r["graph"] == g and int(r["d"]) == d
                             and r["background"] == "mixed" and r["change"] == ch)["max_pair_error"]) * 100
                  for d in ds]
            ax.plot(ds, ys, marker="o", label=g)
        ax.axhline(1.0, color="gray", linestyle=":", label="1% threshold")
        ax.set_xticks(ds)
        ax.set(title=title, xlabel="Block Parameter d (n = 2d+1)", ylabel="Max Pairwise Relative Error (%)")
        ax.grid(alpha=0.2)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Figure 2: Topology-dependent Relative Error Across 8 Graphs (E2 Exact)")
    save_fig(fig, "Figure_2_Topology_dependent_Relative_Error")

    # Figure 3: Matched Comparison between K3,3 and Triangular Prism
    e2_mat = read_csv(OUT / "e2/matched.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    rows_80 = [r for r in e2_mat if int(r["d"]) == 80 and r["background"] == "mixed" and r["change"] == "one"]
    choices = sorted({int(r[k]) for r in rows_80 for k in ("w1", "w2")})
    vmax = max(1.0, max(float(r[k]) * 100 for r in rows_80 for k in ("error_K33", "error_prism")))
    for g, ax in zip(("K33", "prism"), axes):
        grid = np.full((len(choices), len(choices)), np.nan)
        for r in rows_80:
            i, j = choices.index(int(r["w1"])), choices.index(int(r["w2"]))
            grid[i, j] = float(r[f"error_{g}"]) * 100
            if int(r[f"obstruction_{g}"]):
                ax.text(j, i, "+", color="white", weight="bold", ha="center", va="center")
        im = ax.imshow(grid, vmin=0, vmax=vmax, cmap="viridis", origin="lower")
        ax.set_xticks(range(len(choices)), choices)
        ax.set_yticks(range(len(choices)), choices)
        ax.set(title=f"{g} (d=80, mixed, one-block change)", xlabel="Count 02 (w2)", ylabel="Count 01 (w1)")
        fig.colorbar(im, ax=ax, label="Pair Error (%)  [+ > 1%]")
    fig.suptitle("Figure 3: Matched Comparison between K3,3 and Triangular Prism (E2 Exact)")
    save_fig(fig, "Figure_3_Matched_Comparison_K33_vs_Triangular_Prism")

    e3_sum = read_csv(OUT / "pilot/e3/summary.csv")
    e4_sum = read_csv(OUT / "pilot/e4/summary.csv")
    e3_runs = read_csv(OUT / "pilot/e3/runs.csv")
    e4_runs = read_csv(OUT / "pilot/e4/runs.csv")

    # Figure 4: Communication Width versus Relative Error (E3 mixture)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    modes = ("shared", "role", "independent", "matched_shared", "powers", "full")
    for mode in modes:
        part = sorted([r for r in e3_sum if r["scope"] == "all" and r["mode"] == mode], key=lambda x: int(x["width"]))
        ws = [int(r["width"]) for r in part]
        if mode == "full":
            ax1.axhline(float(part[0]["mean_mean"]) * 100, ls="--", color="gray", label="full (w=33)")
            ax2.axhline(float(part[0]["worst_p95_mean"]) * 100, ls="--", color="gray", label="full (w=33)")
        else:
            ax1.errorbar(ws, [float(r["mean_mean"]) * 100 for r in part],
                         yerr=[float(r["mean_sd"] or 0) * 100 for r in part], marker="o", capsize=3, label=mode)
            ax2.errorbar(ws, [float(r["worst_p95_mean"]) * 100 for r in part],
                         yerr=[float(r["worst_p95_sd"] or 0) * 100 for r in part], marker="o", capsize=3, label=mode)
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16], [1, 4, 16])
        ax.set_xlabel("Communication Width per Block (w)")
        ax.grid(alpha=0.2)
    ax1.set(title="(a) Mean Relative Error (mean ± SD)", ylabel="Mean Relative Error (%)")
    ax2.set(title="(b) Per-Tuple Worst P95 Error (mean ± SD)", ylabel="Worst-P95 Relative Error (%)")
    ax2.legend(fontsize=8)
    fig.suptitle("Figure 4: Communication Width versus Relative Error (E3, P3 d=16 mixture, all)")
    save_fig(fig, "Figure_4_Communication_Width_vs_Relative_Error")

    # Figure 5: Effect of Encoder Sharing across Input Distributions (E4)
    fams = ["dir01", "dir1", "dir10", "box", "multiscale", "matched"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), sharex=True)
    for ax, fam in zip(axes.flat, fams):
        for mode, col in [("shared", "#1f77b4"), ("independent", "#d62728"), ("powers", "#2ca02c")]:
            part = sorted([r for r in e4_sum if r["family"] == fam and r["scope"] == "all" and r["mode"] == mode],
                          key=lambda x: int(x["width"]))
            ws = [int(r["width"]) for r in part]
            ax.errorbar(ws, [float(r["mean_mean"]) * 100 for r in part],
                        yerr=[float(r["mean_sd"] or 0) * 100 for r in part],
                        marker="o", capsize=2, color=col, label=mode)
        full_r = next(r for r in e4_sum if r["family"] == fam and r["scope"] == "all" and r["mode"] == "full")
        ax.axhline(float(full_r["mean_mean"]) * 100, ls="--", color="gray", label="full (w=33)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16], [1, 4, 16])
        ax.set(title=fam, ylabel="Mean Rel. Error (%)")
        ax.grid(alpha=0.2)
    axes[1, 1].set_xlabel("Communication Width (w)")
    axes[0, 2].legend(fontsize=8)
    fig.suptitle("Figure 5: Effect of Encoder Sharing across Input Distributions (E4, all, mean ± SD)")
    save_fig(fig, "Figure_5_Effect_of_Encoder_Sharing_across_Input_Distributions")

    # Figure 6: Role-conditioned versus Independent Encoders
    all_rows = e3_sum + e4_sum
    all_fams = ["mixture"] + fams
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(all_fams))
    bw = 0.28
    for ax, w, title in [(axes[0], 4, "(a) Width w=4"), (axes[1], 16, "(b) Width w=16")]:
        for idx, (mode, col) in enumerate([("shared", "#1f77b4"), ("role", "#ff7f0e"), ("independent", "#d62728")]):
            means = [float(next(r for r in all_rows if r["family"] == fam and r["scope"] == "all"
                                and r["mode"] == mode and int(r["width"]) == w)["mean_mean"]) * 100 for fam in all_fams]
            sds = [float(next(r for r in all_rows if r["family"] == fam and r["scope"] == "all"
                              and r["mode"] == mode and int(r["width"]) == w)["mean_sd"] or 0) * 100 for fam in all_fams]
            ax.bar(x + (idx - 1) * bw, means, bw, yerr=sds, capsize=2, color=col, label=mode)
        ax.set_xticks(x, all_fams, rotation=20)
        ax.set(title=title, ylabel="Mean Relative Error (%)")
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 6: Role-conditioned versus Independent Encoders (mean ± SD across 3 seeds)")
    save_fig(fig, "Figure_6_Role_conditioned_vs_Independent_Encoders")

    # Figure 7: Parameter-matched Comparison (shared vs independent vs matched_shared)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, fam in [(axes[0], "mixture"), (axes[1], "dir01")]:
        for mode, col in [("shared", "#1f77b4"), ("independent", "#d62728"), ("matched_shared", "#9467bd")]:
            part = sorted([r for r in all_rows if r["family"] == fam and r["scope"] == "all" and r["mode"] == mode],
                          key=lambda x: int(x["width"]))
            params = [int(r["parameters"]) for r in part]
            means = [float(r["mean_mean"]) * 100 for r in part]
            sds = [float(r["mean_sd"] or 0) * 100 for r in part]
            ax.errorbar(params, means, yerr=sds, marker="o", capsize=3, color=col, label=mode)
            for r, px, py in zip(part, params, means):
                ax.annotate(f"w={r['width']}", (px, py), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax.set(title=f"Family: {fam}", xlabel="Total Trainable Parameters", ylabel="Mean Relative Error (%)")
        ax.grid(alpha=0.2)
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 7: Parameter-matched Comparison (shared vs independent vs matched_shared)")
    save_fig(fig, "Figure_7_Parameter_matched_Comparison")

    # Figure 8: Communication Savings across Input Distributions (highlighting Unreached strict 1% pass)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(all_fams))
    bw = 0.14
    for idx, (mode, w, label, col) in enumerate([
        ("shared", 16, "shared w=16", "#1f77b4"),
        ("role", 16, "role w=16", "#ff7f0e"),
        ("independent", 16, "indep w=16", "#d62728"),
        ("matched_shared", 16, "matched w=16", "#9467bd"),
        ("powers", 16, "powers w=16", "#2ca02c"),
        ("full", 33, "full w=33", "#7f7f7f"),
    ]):
        pts = [float(next(r for r in all_rows if r["family"] == fam and r["scope"] == "all"
                          and r["mode"] == mode and int(r["width"]) == w)["point_pass_mean"]) * 100 for fam in all_fams]
        ax1.bar(x + (idx - 2.5) * bw, pts, bw, color=col, label=label)
    ax1.set_xticks(x, all_fams, rotation=20)
    ax1.set(title="(a) Point-wise <=1% Pass Rate (%)", ylabel="Point-wise Pass Rate (%)")
    ax1.grid(axis="y", alpha=0.2)
    ax1.legend(fontsize=7.5, ncol=2)

    ax2.axis("off")
    widths_table = []
    for fam in all_fams:
        widths_table.append([fam, "Unreached", "Unreached", "Unreached", "Unreached", "Unreached", "N/A (All Unreached)"])
    tbl = ax2.table(cellText=widths_table,
                    colLabels=["Family", "shared", "role", "indep", "matched", "powers", "Saving"],
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.55)
    ax2.set_title("(b) Minimum Width for 100% Tuple Pass <=1% (All Seeds)\n[Strict all-query criterion: Unreached across Pilot grid]")
    fig.suptitle("Figure 8: Communication Savings across Input Distributions (Strict Threshold Status: Unreached)")
    save_fig(fig, "Figure_8_Communication_Savings_across_Input_Distributions")

    # Figure 9: Training and Inference Cost
    all_runs = [r for r in (e3_runs + e4_runs) if r["scope"] == "all"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
    labels, tr_m, tr_s, te_m, te_s, vr_m = [], [], [], [], [], []
    for mode in modes:
        ws = [33] if mode == "full" else [1, 4, 16]
        for w in ws:
            sub = [r for r in all_runs if r["mode"] == mode and int(r["width"]) == w]
            labels.append(f"{mode}\nw={w}" if mode != "full" else "full\nw=33")
            tr_vals = [float(r["train_validation_seconds"]) for r in sub]
            te_vals = [float(r["test_seconds"]) * 1000 for r in sub]
            vr_vals = [float(r["peak_allocated_mib"]) for r in sub]
            tr_m.append(mean(tr_vals))
            tr_s.append(stdev(tr_vals))
            te_m.append(mean(te_vals))
            te_s.append(stdev(te_vals))
            vr_m.append(max(vr_vals))
    xi = np.arange(len(labels))
    ax1.bar(xi, tr_m, yerr=tr_s, capsize=2, color="#1f77b4")
    ax1.set(title="(a) Train+Valid Time (s)", ylabel="Seconds (mean ± SD)")
    ax2.bar(xi, te_m, yerr=te_s, capsize=2, color="#2ca02c")
    ax2.set(title="(b) Test Inference Time (ms)", ylabel="Milliseconds (mean ± SD)")
    ax3.bar(xi, vr_m, color="#ff7f0e")
    ax3.set(title="(c) Max Peak Allocated VRAM", ylabel="MiB")
    for ax in (ax1, ax2, ax3):
        ax.set_xticks(xi, labels, rotation=60, fontsize=7)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Figure 9: Training and Inference Cost Across All 336 Pilot Runs (RTX 5090)")
    save_fig(fig, "Figure_9_Training_and_Inference_Cost")


def export_tables():
    e1_bits = read_csv(OUT / "e1/min_bits.csv")
    e1_mini = read_csv(OUT / "e1/minimax.csv")
    e2_sum = read_csv(OUT / "e2/summary.csv")
    e3_runs = read_csv(OUT / "pilot/e3/runs.csv")
    e4_runs = read_csv(OUT / "pilot/e4/runs.csv")
    e3_sum = read_csv(OUT / "pilot/e3/summary.csv")
    e4_sum = read_csv(OUT / "pilot/e4/summary.csv")
    e3_pair = read_csv(OUT / "pilot/e3/paired.csv")
    e4_pair = read_csv(OUT / "pilot/e4/paired.csv")

    # Paired aggregate across all 4 scopes
    paired_agg = defaultdict(list)
    for r in e3_pair + e4_pair:
        paired_agg[(r["family"], r["scope"], r["mode"], int(r["width"]))].append(r)

    paired_summary = []
    for (fam, sc, mode, w), items in sorted(paired_agg.items()):
        dm = [float(x["mean_minus_shared"]) for x in items]
        dmed = [float(x["median_minus_shared"]) for x in items]
        dwp95 = [float(x["worst_p95_minus_shared"]) for x in items]
        dpt = [float(x["point_pass_minus_shared"]) for x in items]
        signs = [1 if v < 0 else (-1 if v > 0 else 0) for v in dm]
        paired_summary.append(dict(
            family=fam, scope=sc, mode=mode, width=w, seeds=len(items),
            mean_diff=mean(dm), mean_diff_sd=stdev(dm),
            median_diff=mean(dmed), worst_p95_diff=mean(dwp95),
            point_pass_diff=mean(dpt),
            seed_disagreement=len(set(signs)) > 1,
            per_seed_mean_diff=dm,
        ))

    # Cases where shared beats independent (on mean_mean)
    all_sum = e3_sum + e4_sum
    shared_beats_indep = []
    indep_beats_shared = []
    for fam in ["mixture", "dir01", "dir1", "dir10", "box", "multiscale", "matched"]:
        for w in [1, 4, 16]:
            sh = next(r for r in all_sum if r["family"] == fam and r["scope"] == "all" and r["mode"] == "shared" and int(r["width"]) == w)
            ind = next(r for r in all_sum if r["family"] == fam and r["scope"] == "all" and r["mode"] == "independent" and int(r["width"]) == w)
            if float(sh["mean_mean"]) <= float(ind["mean_mean"]):
                shared_beats_indep.append((fam, w, float(sh["mean_mean"]), float(ind["mean_mean"])))
            else:
                indep_beats_shared.append((fam, w, float(sh["mean_mean"]), float(ind["mean_mean"])))

    payload = {
        "e1_rows_minimax": len(e1_mini),
        "e1_rows_min_bits": len(e1_bits),
        "e2_summary_rows": len(e2_sum),
        "shared_beats_indep_count": len(shared_beats_indep),
        "shared_beats_indep": shared_beats_indep,
        "indep_beats_shared_count": len(indep_beats_shared),
        "indep_beats_shared": indep_beats_shared,
        "paired_summary": paired_summary,
    }
    with open(ROOT / "exp_mgmt/report_tables.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved 9 paper figures to {PAPER_FIG}")
    print(f"shared <= independent on mean: {len(shared_beats_indep)}/{len(shared_beats_indep)+len(indep_beats_shared)} (family, width) conditions")


if __name__ == "__main__":
    make_figures()
    export_tables()

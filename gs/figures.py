"""用已完成的 CSV 制图。Linux 无桌面服务器不需要图形会话。"""
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder/(name+".pdf"), bbox_inches="tight")
    fig.savefig(folder/(name+".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_all(out, profile):
    data = out / "e1" / "minimax.csv"
    if data.is_file():
        groups = defaultdict(list)
        for row in read(data):
            if row["bits"] == "1":
                groups[row["graph"],row["d"]].append(row)
        for (graph,d), rows in groups.items():
            fig, ax = plt.subplots(figsize=(6,4))
            for mode in sorted({r["mode"] for r in rows}):
                xy = sorted((int(r["amplitude"]),float(r["error"])*100)
                            for r in rows if r["mode"]==mode)
                ax.plot(*zip(*xy), marker="o", label=mode)
            ax.set(title=f"{graph}, d={d}, one bit per block",
                   xlabel="Perturbation amplitude (%)", ylabel="Minimax relative error (%)")
            ax.axhline(1., linestyle=":", color="gray")
            ax.legend()
            save(fig, out/"e1"/"figures", f"{graph}_d{d}_onebit")
    data = out / "e2" / "matched.csv"
    if data.is_file():
        groups = defaultdict(list)
        for r in read(data):
            groups[r["d"],r["background"],r["change"]].append(r)
        for (d,bg,change), rows in groups.items():
            choices = sorted({int(r[k]) for r in rows for k in ("w1","w2")})
            fig, axes = plt.subplots(1,2,figsize=(9,4))
            vmax = max(1., max(float(r[k])*100 for k in ("error_K33","error_prism") for r in rows))
            for graph, ax in zip(("K33","prism"),axes):
                grid = np.full((len(choices),)*2, np.nan)
                for row in rows:
                    i,j = [choices.index(int(row[k])) for k in ("w1","w2")]
                    grid[i,j] = float(row["error_"+graph])*100
                    if int(row["obstruction_"+graph]):
                        ax.text(j,i,"+",color="white",weight="bold",ha="center",va="center")
                im = ax.imshow(grid, vmin=0, vmax=vmax, cmap="viridis",origin="lower")
                ax.set_xticks(range(len(choices)),choices)
                ax.set_yticks(range(len(choices)),choices)
                ax.set(title=f"{graph}, d={d}, {bg}, {change}",xlabel="Count 02",ylabel="Count 01")
                fig.colorbar(im,ax=ax,label="Joint error (%)   + above 1%")
            save(fig, out/"e2"/"figures", f"d{d}_{bg}_{change}")
    for stage in ("e3","e4"):
        root = out/profile/stage
        if not (root/"summary.csv").exists():
            continue
        groups = defaultdict(list)
        for r in read(root/"summary.csv"):
            if r["scope"] in ("all","heldout"):
                groups[r["graph"],r["d"],r["family"],r["hidden"],r["scope"]].append(r)
        for (g,d,fam,h,scope), rows in groups.items():
            fig, (a,b) = plt.subplots(1,2,figsize=(11,4.5))
            for mode in ("shared","role","independent","matched_shared","powers","full"):
                part = sorted([r for r in rows if r["mode"]==mode],key=lambda x:int(x["width"]))
                if not part:
                    continue
                widths = [int(r["width"]) for r in part]
                label = mode+(" *" if any(r["complete_seeds"]!="True" for r in part) else "")
                for ax, key in ((a,"worst_p95"),(b,"tuple_pass")):
                    yy = [float(r[key+"_mean"])*100 for r in part]
                    sd = [float(r[key+"_sd"] or 0)*100 for r in part]
                    if mode == "full":
                        ax.axhline(yy[0], ls="--",color="gray",label=label)
                    else:
                        ax.errorbar(widths,yy,yerr=sd,marker="o",capsize=2,label=label)
            for ax in (a,b):
                ax.set_xscale("log",base=2)
                ax.set_xlabel("Coordinates per block")
                ax.grid(alpha=.15)
            a.set_ylabel("P95 of per-tuple worst relative error (%)")
            b.set_ylabel("Tuples passing every evaluated count (%)")
            b.legend(fontsize=8)
            fig.suptitle(f"{g}   d={d}   {fam}   hidden={h}   {scope}    |   mean +/- SD  (* incomplete seeds)")
            save(fig, root/"figures", f"{g}_d{d}_{fam}_h{h}_{scope}")

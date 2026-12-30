#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the LaTeX course report."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Clean academic style with WenQuanYi Zen Hei for Chinese labels
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["WenQuanYi Zen Hei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# Palette (colorblind-friendly academic palette)
C_TEAL = "#00726A"
C_DARK = "#1B3A4B"
C_ORANGE = "#D95F02"
C_BLUE = "#3B6FB6"
C_PURPLE = "#7A5195"
C_PINK = "#C0396B"
C_GRAY = "#7D8590"
C_LIGHT = "#A8C6C0"


def load_summary():
    rows = {}
    with (ROOT / "docs" / "results" / "summary.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["dataset"], r["tag"])] = {
                k: float(v) if k not in ("dataset", "tag") else v for k, v in r.items()
            }
    return rows


def load_curves():
    html = (ROOT / "docs" / "results" / "report-0.html").read_text(encoding="utf-8")
    m = re.search(r"const all=(\{.*?\});\n", html)
    assert m, "Failed to parse embedded curves from docs/results/report-0.html"
    return json.loads(m.group(1))


def fig1_diagnostics():
    stats = json.loads((ROOT / "docs/results/fig1.json").read_text(encoding="utf-8"))
    summary = load_summary()
    fig, (a,b) = plt.subplots(1, 2, figsize=(11, 4.25), gridspec_kw={'width_ratios':[1.24,1]})
    ds = ["grocery","ml1m"]
    y = np.arange(4)[::-1]
    a.set_xscale("log")
    a.set_xlim(0.00033, 95)
    a.set_ylim(-.55, 3.55)
    a.set_xticks([.001,.01,.1,1,10],labels=["0.001","0.01","0.1","1","10"])
    a.set_yticks(y, labels=["Grocery   第 1 层","Grocery   第 2 层","ML-1M   第 1 层","ML-1M   第 2 层"])
    a.axvline(1,color=C_GRAY,lw=1,ls="--")
    a.set_title("(a)  超图与局部图的输出范数比", pad=10)
    for tag,col,off,mark in [("HCCF",C_ORANGE,6,"o"),("SemHCCF",C_TEAL,-6,"D")]:
        vals=[]
        for key in ds:
            rec=stats[key][tag]
            assert rec["epoch"]==summary[key,tag]["best_epoch"]
            assert abs(rec["test_ndcg20"]-summary[key,tag]["test_NDCG@20"]) < 1e-6
            for layer in rec["layers"]:
                vals.append(layer["hyper"]/layer["gcn"])
        if tag=="HCCF":
            hi=vals
        else:
            a.hlines(y,vals,hi,color="#BCCACE",linewidth=1.7,zorder=1)
        a.scatter(vals,y,s=44,marker=mark,label=tag,color=col,zorder=2)
        for k,v in zip(y,vals):
            a.annotate(f"{v:.2f}" if tag=="HCCF" else f"{v:.5f}", (v,k), xytext=(off,0),
                       textcoords="offset points",ha="left" if off>0 else "right",va="center",fontsize=10,color=col)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=10)
    b.set_title("(b)  用户间的平均余弦相似度",pad=10)
    x=np.arange(2)
    for dx,field,name,col in [(-.17,"raw","中心化前",C_BLUE),(.17,"centered","中心化后",C_TEAL)]:
        bars=b.bar(x+dx,[stats[key]["semantic"][field] for key in ds],.32,color=col,label=name)
        b.bar_label(bars,fmt="%.4f",padding=3,color=col,fontsize=10)
    b.set_ylim(0,1.12)
    b.set_xticks(x,labels=["Grocery","ML-1M"])
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=10)
    for ax in a,b:
        ax.tick_params(labelsize=10)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT/"fig1_diagnostics.pdf",bbox_inches="tight")
    plt.close(fig)


def fig3_main_comparison(summary):
    """Break down HR by the rank of the first hit."""
    fig,axes=plt.subplots(1,2,figsize=(11,3.40))
    tags=["HCCF","LightGCN","BPRMF","SemHCCF","SemAddHyper"]
    for a,d,n,title in zip(axes,["grocery","ml1m"],[14681,226],["(a)  Grocery","(b)  ML-1M"]):
        y=np.arange(len(tags))[::-1]
        def count(k):
            x=np.array([summary[d,t][f"test_HR@{k}"]*n for t in tags])
            assert np.allclose(x, np.round(x))
            return x.round().astype(int)
        first,total=count(10),count(20)
        extra=total-first
        a.set_axisbelow(True)
        a.grid(False)
        a.barh(y,first,.62,color=C_TEAL)
        a.barh(y,extra,.62,left=first,color="#B8DEDA")
        for i,h,t in zip(y,first,total):
            a.text(h/2,i,str(h),va="center",ha="center",color="white",fontsize=10.5)
            a.text((h+t)/2,i,str(t-h),va="center",ha="center",color=C_DARK,fontsize=10.5)
            a.text(t+max(total)*.018,i,str(t),va="center",ha="left",color=C_DARK,weight="bold",fontsize=10.5)
        a.set_yticks(y,labels=["HCCF","LightGCN","BPRMF","SemHCCF","Dual"],fontsize=10)
        a.set_xticks([])
        a.set_xlim(0,max(total)*1.15)
        a.spines["bottom"].set_visible(False)
        a.spines["left"].set_visible(False)
        a.tick_params(length=0)
        a.set_title(f"{title}  ·  {n:,} 人")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT/"fig3_main_comparison.pdf",bbox_inches="tight")
    plt.close(fig)


def fig4_val_curves(curves):
    """Fig 4: Validation NDCG@20 training trajectories from verified epochs.csv."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.08), dpi=300)

    g_specs = [
        ("SemHCCF", "SemHCCF", C_TEAL, 2.3, "-"),
        ("SemNorm", "无语义分支", C_LIGHT, 1.8, "--"),
        ("HCCF", "HCCF（原版）", C_ORANGE, 2.0, "-"),
        ("LightGCN", "LightGCN", C_BLUE, 1.6, "-."),
        ("DirectAU", "DirectAU", C_PURPLE, 1.4, ":"),
        ("BPRMF", "BPRMF", C_GRAY, 1.3, ":"),
    ]
    for tag, lbl, col, lw, ls in g_specs:
        r = curves["grocery"][tag]
        ep = np.arange(1, len(r["curve"]) + 1)
        ax1.plot(ep, r["curve"], label=lbl, color=col, linewidth=lw, linestyle=ls)
        be = int(r["best_epoch"])
        ax1.scatter([be], [r["curve"][be - 1]], color=col, edgecolor="white", s=38, zorder=5)
    ax1.set_xlabel("训练轮次")
    ax1.set_ylabel("验证集 NDCG@20")
    ax1.set_title("(a) Amazon Grocery 验证集收敛曲线")
    ax1.legend(frameon=False, loc="lower right", ncol=2, fontsize=9.6)

    m_specs = [
        ("SemAddHyper", "Dual", C_TEAL, 2.3, "-"),
        ("SemNorm", "无语义分支", C_LIGHT, 1.8, "--"),
        ("HCCF", "HCCF（原版）", C_ORANGE, 2.0, "-"),
        ("BPRMF", "BPRMF", C_DARK, 1.7, "-."),
        ("NeuMF", "NeuMF", C_PURPLE, 1.5, ":"),
        ("LightGCN", "LightGCN", C_BLUE, 1.6, "-."),
    ]
    m_specs.insert(1,("SemHCCF", "SemHCCF", C_PINK, 1.5, "-"))
    for tag, lbl, col, lw, ls in m_specs:
        r = curves["ml1m"][tag]
        ep = np.arange(1, len(r["curve"]) + 1)
        ax2.plot(ep, r["curve"], label=lbl, color=col, linewidth=lw, linestyle=ls)
        be = int(r["best_epoch"])
        ax2.scatter([be], [r["curve"][be - 1]], color=col, edgecolor="white", s=38, zorder=5)
    ax2.set_xlabel("训练轮次")
    ax2.set_ylabel("验证集 NDCG@20")
    ax2.set_title("(b) MovieLens-1M 验证集收敛曲线")
    ax2.legend(frameon=False, loc="lower right", ncol=2, fontsize=9.6)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig4_val_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_ablation(summary):
    fig,axes=plt.subplots(1,2,figsize=(11,2.55))
    for ax,d,title in zip(axes,["grocery","ml1m"],["(a)  Grocery","(b)  ML-1M"]):
        tags=["SemNorm","SemHCCF","SemAddHyper"]
        vals=[summary[d,t]["test_NDCG@20"] for t in tags]
        ax.set_axisbelow(True)
        bars=ax.bar([0,1,2],vals,color=[C_GRAY,C_TEAL,C_BLUE],width=.5)
        ax.bar_label(bars,fmt="%.5f",padding=2,fontsize=10)
        ax.set_ylim(0,max(vals)*1.28)
        ax.set_xticks([0,1,2],labels=["无语义分支","SemHCCF","Dual"],fontsize=10)
        ax.set_ylabel("NDCG@20")
        ax.set_title(title)
    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT/"fig5_ablation.pdf",bbox_inches="tight")
    plt.close(fig)


def fig6_hyperparams(summary):
    fig,axes=plt.subplots(1,3,figsize=(11.2,2.7),sharey=True)
    sweeps = [
        ("语义重建权重 $\\lambda_{\\mathrm{sem}}$",
         ["0.00", "0.02", "0.05", "0.10", "0.30"],
         ["SemNorm", "SemReg002", "SemReg005", "SemHCCF", "SemReg03"]),
        ("超边数量 $K_h$",
         ["64", "128", "256"],
         ["SemH64", "SemHCCF", "SemH256"]),
        ("超图残差权重 $\\alpha$",
         ["0.05", "0.15", "0.30"],
         ["SemW005", "SemHCCF", "SemW03"]),
    ]

    for ax,(title,xticks,tags) in zip(axes,sweeps):
        x=np.arange(len(tags))
        ax.axhline(0,color=C_GRAY,linewidth=.9,ls="--")
        for ds,marker,col,name in [("grocery","o",C_TEAL,"Grocery"),("ml1m","s",C_ORANGE,"ML-1M")]:
            diff=[1000*(summary[ds,t]["test_NDCG@20"]-summary[ds,"SemHCCF"]["test_NDCG@20"]) for t in tags]
            ax.plot(x,diff,lw=1.7,marker=marker,markersize=5,color=col,label=name)
        ax.set_title(title)
        ax.set_xticks(x,labels=xticks,fontsize=10)
        ax.set_ylim(-3.4,5.3)
    axes[0].set_ylabel(r"$\Delta$ NDCG@20  ($\times 10^{-3}$)")
    axes[2].legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT/"fig6_hyperparams.pdf",bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    s = load_summary()
    c = load_curves()
    fig1_diagnostics()
    fig3_main_comparison(s)
    fig4_val_curves(c)
    fig5_ablation(s)
    fig6_hyperparams(s)
    for p in sorted(OUT.glob("*.pdf")):
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")

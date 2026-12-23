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

# Clean academic style with Noto Sans CJK SC for Chinese labels
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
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
    """Fig 1: Spectral norm explosion (left) + semantic prior anisotropy (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=300)

    # Left: L1 & L2 Hyper/GCN norm ratios
    groups = ["Grocery L1", "Grocery L2", "ML-1M L1", "ML-1M L2"]
    hccf_ratios = [0.7515 / 0.1457, 2.9290 / 0.4586, 0.4201 / 0.0496, 2.1288 / 0.2373]
    sem_ratios = [0.327, 0.143, 0.327, 0.143]

    x = np.arange(len(groups))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hccf_ratios, w, label="原版 HCCF（未归一化超图）", color=C_ORANGE, alpha=0.9)
    b2 = ax1.bar(x + w / 2, sem_ratios, w, label="SemHCCF（谱归一化超图）", color=C_TEAL, alpha=0.95)
    ax1.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.2, label="均衡基准线 (1.0×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("超图 / GCN 嵌入 $L_2$ 范数比")
    ax1.set_title("(a) 超图卷积谱范数爆炸诊断")
    ax1.set_ylim(0, 10.6)
    for bar, v in zip(b1, hccf_ratios):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.1f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_ORANGE)
    for bar, v in zip(b2, sem_ratios):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f}×", ha="center", va="bottom", fontsize=8, color=C_TEAL)
    ax1.legend(frameon=False, loc="upper left")

    # Right: User semantic prior pairwise cosine similarity before/after centering
    ds_labels = ["Amazon Grocery", "MovieLens-1M"]
    raw_cos = [0.5946, 0.9371]
    cen_cos = [0.0128, 0.2509]
    x2 = np.arange(len(ds_labels))
    w2 = 0.34
    b3 = ax2.bar(x2 - w2 / 2, raw_cos, w2, label="原始池化用户语义先验", color=C_PINK, alpha=0.88)
    b4 = ax2.bar(x2 + w2 / 2, cen_cos, w2, label="均值中心化后用户先验", color=C_BLUE, alpha=0.92)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_labels)
    ax2.set_ylabel("用户语义先验两两余弦相似度均值")
    ax2.set_title("(b) 预训练语义嵌入各向异性诊断")
    ax2.set_ylim(0, 1.12)
    for bar, v in zip(b3, raw_cos):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_PINK)
    for bar, v in zip(b4, cen_cos):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_BLUE)
    ax2.legend(frameon=False, loc="upper left")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig1_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_main_comparison(summary):
    """Fig 3: Main full-ranking NDCG@20 (bars) & Recall@20 (line) with clean vertical separation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)

    # Panel A: Amazon Grocery
    g_tags = ["BUIR", "NeuMF", "BPRMF", "DirectAU", "HCCF", "LightGCN", "SemHCCF", "SemH256"]
    g_names = ["BUIR", "NeuMF", "BPRMF", "DirectAU", "HCCF", "LightGCN", "SemHCCF", "SemHCCF\n($K_h$=256)"]
    g_ndcg = [summary[("grocery", t)]["test_NDCG@20"] for t in g_tags]
    g_rec = [summary[("grocery", t)]["test_RECALL@20"] for t in g_tags]
    x = np.arange(len(g_tags))
    colors_n = [C_GRAY] * 4 + [C_ORANGE, C_BLUE, C_TEAL, C_DARK]
    b1 = ax1.bar(x, g_ndcg, width=0.56, color=colors_n, edgecolor="white", linewidth=0.6, label="NDCG@20（柱状，左轴）")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.grid(False)
    l1 = ax1_r.plot(x, g_rec, color=C_PINK, marker="o", linewidth=1.9, markersize=5.2, label="Recall@20（折线，右轴）")
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_names, rotation=24, ha="right", fontsize=8.2)
    ax1.set_ylabel("测试集 NDCG@20")
    ax1_r.set_ylabel("测试集 Recall@20", color=C_PINK)
    ax1_r.tick_params(axis="y", colors=C_PINK)
    # Mathematically separate bars (<=0.67 height) from Recall@20 curve (0.31..0.89 height)
    ax1.set_ylim(0, 0.043)
    ax1_r.set_ylim(0, 0.076)
    ax1.set_title("(a) Amazon Grocery（全量排序）")
    for bar, v, t in zip(b1, g_ndcg, g_tags):
        weight = "bold" if t in ("SemHCCF", "SemH256", "HCCF") else "normal"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.0006, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=7.4, fontweight=weight)
    ax1.annotate("+13.5% vs HCCF", xy=(6, g_ndcg[6] + 0.0018), xytext=(1.2, 0.0385),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                 fontsize=8.4, fontweight="bold", color=C_TEAL)
    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()

    # Panel B: MovieLens-1M
    m_tags = ["DirectAU", "HCCF", "BUIR", "LightGCN", "SemNorm", "NeuMF", "SemAddHyper", "BPRMF"]
    m_names = ["DirectAU", "HCCF", "BUIR", "LightGCN", "SemHCCF\nw/o Sem", "NeuMF", "SemHCCF\n-Dual", "BPRMF"]
    m_ndcg = [summary[("ml1m", t)]["test_NDCG@20"] for t in m_tags]
    m_rec = [summary[("ml1m", t)]["test_RECALL@20"] for t in m_tags]
    x2 = np.arange(len(m_tags))
    colors_m = [C_GRAY, C_ORANGE, C_GRAY, C_BLUE, C_LIGHT, C_GRAY, C_TEAL, C_DARK]
    b2 = ax2.bar(x2, m_ndcg, width=0.56, color=colors_m, edgecolor="white", linewidth=0.6)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x2, m_rec, color=C_PINK, marker="o", linewidth=1.9, markersize=5.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, rotation=24, ha="right", fontsize=8.2)
    ax2.set_ylabel("测试集 NDCG@20")
    ax2_r.set_ylabel("测试集 Recall@20", color=C_PINK)
    ax2_r.tick_params(axis="y", colors=C_PINK)
    ax2.set_ylim(0, 0.148)
    ax2_r.set_ylim(0, 0.126)
    ax2.set_title("(b) MovieLens-1M（全量排序）")
    for bar, v, t in zip(b2, m_ndcg, m_tags):
        weight = "bold" if t in ("SemAddHyper", "HCCF", "BPRMF") else "normal"
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.0020, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=7.4, fontweight=weight)
    ax2.annotate("+34.7% vs HCCF\nRecall@20 第 1", xy=(6, m_ndcg[6] + 0.005), xytext=(0.4, 0.126),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.10"),
                 fontsize=8.2, fontweight="bold", color=C_TEAL)

    fig.legend(h1 + h2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=2, frameon=False, fontsize=8.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
    fig.savefig(OUT / "fig3_main_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_val_curves(curves):
    """Fig 4: Validation NDCG@20 training trajectories from verified epochs.csv."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=300)

    g_specs = [
        ("SemHCCF", "SemHCCF", C_TEAL, 2.3, "-"),
        ("SemNorm", "SemHCCF w/o Sem", C_LIGHT, 1.8, "--"),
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
    ax1.set_xlabel("训练轮次 (Epoch)")
    ax1.set_ylabel("验证集 NDCG@20")
    ax1.set_title("(a) Amazon Grocery 验证集收敛曲线")
    ax1.legend(frameon=False, loc="lower right", ncol=2, fontsize=8)

    m_specs = [
        ("SemAddHyper", "SemHCCF-Dual", C_TEAL, 2.3, "-"),
        ("SemNorm", "SemHCCF w/o Sem", C_LIGHT, 1.8, "--"),
        ("HCCF", "HCCF（原版）", C_ORANGE, 2.0, "-"),
        ("BPRMF", "BPRMF", C_DARK, 1.7, "-."),
        ("NeuMF", "NeuMF", C_PURPLE, 1.5, ":"),
        ("LightGCN", "LightGCN", C_BLUE, 1.6, "-."),
    ]
    for tag, lbl, col, lw, ls in m_specs:
        r = curves["ml1m"][tag]
        ep = np.arange(1, len(r["curve"]) + 1)
        ax2.plot(ep, r["curve"], label=lbl, color=col, linewidth=lw, linestyle=ls)
        be = int(r["best_epoch"])
        ax2.scatter([be], [r["curve"][be - 1]], color=col, edgecolor="white", s=38, zorder=5)
    ax2.set_xlabel("训练轮次 (Epoch)")
    ax2.set_ylabel("验证集 NDCG@20")
    ax2.set_title("(b) MovieLens-1M 验证集收敛曲线")
    ax2.legend(frameon=False, loc="lower right", ncol=2, fontsize=8)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig4_val_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def fig5_ablation(summary):
    """Fig 5: Ablation study on both datasets (NDCG@20 and Recall@20)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=300)

    g_tags = ["noSSL", "HCCF", "SemNoSSL", "SemNorm", "SemAddHyper", "SemHCCF"]
    g_lbls = ["HCCF\nw/o SSL", "HCCF\n（原版）", "SemHCCF\nw/o SSL", "SemHCCF\nw/o Sem", "SemHCCF\n-Dual", "SemHCCF\n（默认）"]
    g_ndcg = [summary[("grocery", t)]["test_NDCG@20"] for t in g_tags]
    cols_g = [C_GRAY, C_ORANGE, C_PURPLE, C_BLUE, C_PINK, C_TEAL]
    x1 = np.arange(len(g_tags))
    bars1 = ax1.bar(x1, g_ndcg, width=0.56, color=cols_g, alpha=0.92)
    ax1.axhline(summary[("grocery", "HCCF")]["test_NDCG@20"], color=C_ORANGE, linestyle="--", lw=1.0, alpha=0.7)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(g_lbls, fontsize=8.2)
    ax1.set_ylabel("测试集 NDCG@20")
    ax1.set_ylim(0, 0.0325)
    ax1.set_title("(a) Amazon Grocery 组件消融")
    for b, v in zip(bars1, g_ndcg):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.0005, f"{v:.5f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    m_tags = ["HCCF", "SemSSL001", "SemHCCF", "SemNorm", "SemAddHyper"]
    m_lbls = ["HCCF\n（原版）", "SemHCCF\n($\\lambda_1=10^{-3}$)", "SemHCCF\n（仅重建）", "SemHCCF\nw/o Sem", "SemHCCF\n-Dual"]
    m_ndcg = [summary[("ml1m", t)]["test_NDCG@20"] for t in m_tags]
    cols_m = [C_ORANGE, C_PURPLE, C_LIGHT, C_BLUE, C_TEAL]
    x2 = np.arange(len(m_tags))
    bars2 = ax2.bar(x2, m_ndcg, width=0.52, color=cols_m, alpha=0.92)
    ax2.axhline(summary[("ml1m", "HCCF")]["test_NDCG@20"], color=C_ORANGE, linestyle="--", lw=1.0, alpha=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_lbls, fontsize=8.2)
    ax2.set_ylabel("测试集 NDCG@20")
    ax2.set_ylim(0, 0.108)
    ax2.set_title("(b) MovieLens-1M 组件消融")
    for b, v in zip(bars2, m_ndcg):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0016, f"{v:.5f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig5_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def fig6_hyperparams(summary):
    """Fig 6: 1x3 hyperparameter sensitivity curves across both datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), dpi=300)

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

    all_lines = None
    for idx, (title, xticks, tags) in enumerate(sweeps):
        ax = axes[idx]
        x = np.arange(len(tags))
        yg = [summary[("grocery", t)]["test_NDCG@20"] for t in tags]
        ym = [summary[("ml1m", t)]["test_NDCG@20"] for t in tags]

        l1 = ax.plot(x, yg, color=C_TEAL, marker="o", lw=2.0, markersize=6, label="Amazon Grocery NDCG@20")
        ax.set_xticks(x)
        ax.set_xticklabels(xticks)
        ax.set_xlim(-0.48, len(tags) - 0.52)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.set_ylabel("Grocery NDCG@20", color=C_TEAL)
        ax.tick_params(axis="y", colors=C_TEAL)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        l2 = ax_r.plot(x, ym, color=C_ORANGE, marker="s", lw=1.8, linestyle="--", markersize=5.5, label="MovieLens-1M NDCG@20")
        ax_r.set_ylabel("ML-1M NDCG@20", color=C_ORANGE)
        ax_r.tick_params(axis="y", colors=C_ORANGE)

        g_span = max(max(yg) - min(yg), 0.0005)
        m_span = max(max(ym) - min(ym), 0.0008)
        if idx == 0:
            # Opposite trends: Grocery rises, ML-1M falls; keep clean margins
            ax.set_ylim(min(yg) - 0.45 * g_span, max(yg) + 0.45 * g_span)
            ax_r.set_ylim(min(ym) - 0.45 * m_span, max(ym) + 0.45 * m_span)
            g_off, m_off = (0, 7), (0, -13)
            # At x=0 Grocery is low and ML-1M is high; put ML-1M above, Grocery below
            for i, (xi, yi) in enumerate(zip(x, yg)):
                dy = -13 if i == 0 else 7
                ax.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4, color=C_TEAL)
            for i, (xi, yi) in enumerate(zip(x, ym)):
                if i in (0, 2):
                    xy_off = (0, 7)
                elif i == 4:
                    xy_off = (-4, -13)
                else:
                    xy_off = (0, -13)
                ax_r.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=xy_off, ha="center", fontsize=7.4, color=C_ORANGE)
        else:
            # Parallel trends: vertically separate Grocery (upper band) & ML-1M (lower band)
            ax.set_ylim(min(yg) - 1.35 * g_span, max(yg) + 0.55 * g_span)
            ax_r.set_ylim(min(ym) - 0.55 * m_span, max(ym) + 1.35 * m_span)
            for xi, yi in zip(x, yg):
                ax.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.4, color=C_TEAL)
            for xi, yi in zip(x, ym):
                ax_r.annotate(f"{yi:.4f}", (xi, yi), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.4, color=C_ORANGE)

        if idx == 0:
            all_lines = l1 + l2

    fig.legend(all_lines, [l.get_label() for l in all_lines],
               loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.8)
    fig.savefig(OUT / "fig6_hyperparams.pdf", bbox_inches="tight")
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

# -*- coding: utf-8 -*-
"""Generate polished charts for MioVerse group-meeting PPT."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "group_meeting_figs"
OUT.mkdir(parents=True, exist_ok=True)

# Prefer Chinese-capable fonts on Windows
for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
    try:
        path = font_manager.findfont(name, fallback_to_default=False)
        if path and "DejaVu" not in path:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    except Exception:
        continue
else:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#F7FAFC"
plt.rcParams["axes.edgecolor"] = "#CBD5E0"
plt.rcParams["axes.labelcolor"] = "#1E293B"
plt.rcParams["xtick.color"] = "#4A5568"
plt.rcParams["ytick.color"] = "#4A5568"
plt.rcParams["text.color"] = "#1E293B"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linewidth"] = 0.8
plt.rcParams["grid.alpha"] = 0.9

NAVY = "#1A365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
CORAL = "#C53030"
AMBER = "#D69E2E"
SLATE = "#1E293B"
MUTED = "#64748B"
LIGHT = "#EBF4FF"
GREEN = "#2F855A"
PURPLE = "#6B46C1"


def save(fig, name: str):
    path = OUT / name
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def fig_wall_compare():
    methods = ["PIBT", "M0", "PP", "ECBS", "Hier", "Ours"]
    walls = [40.5, 1478, 1716, 543, 1032, 15.4]
    full = [8, 4, 1, 20, 20, 20]
    colors = [MUTED, MUTED, MUTED, AMBER, AMBER, TEAL]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    x = np.arange(len(methods))
    bars = ax.bar(x, walls, color=colors, width=0.62, zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("平均墙钟 wall (s, log)", fontsize=12)
    ax.set_title("SH01–20：墙钟对比（log 轴）· 完成率标注", fontsize=14, color=NAVY, pad=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=12)
    ax.set_ylim(5, 4000)
    for b, w, f in zip(bars, walls, full):
        ax.text(
            b.get_x() + b.get_width() / 2,
            w * 1.18,
            f"{w:.0f}s\nfull {f}/20",
            ha="center",
            va="bottom",
            fontsize=9,
            color=SLATE,
            fontweight="bold",
        )
    ax.axhline(15.4, color=TEAL, ls="--", lw=1.2, alpha=0.7, zorder=2)
    ax.annotate(
        "Ours ≈ 15.4s · 相对 ECBS ~35× / Hier ~67×",
        xy=(5, 15.4),
        xytext=(2.2, 60),
        fontsize=10,
        color=TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2),
    )
    save(fig, "fig_wall_compare.png")


def fig_completion_heatmap():
    methods = ["PIBT", "M0", "PP", "ECBS", "Hier", "Ours"]
    tiers = ["Easy", "Medium", "Hard", "ALL"]
    data = np.array(
        [
            [1, 0, 0, 1],
            [2, 2, 0, 4],
            [0, 0, 0, 0],
            [17, 9, 1, 27],
            [8, 10, 3, 21],
            [30, 30, 30, 90],
        ],
        dtype=float,
    )
    # normalize by max per column for color, but annotate absolute
    denom = np.array([30, 30, 30, 90], dtype=float)
    norm = data / denom

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    im = ax.imshow(norm, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4))
    ax.set_yticks(range(6))
    ax.set_xticklabels(tiers, fontsize=12)
    ax.set_yticklabels(methods, fontsize=12)
    ax.set_title("SYN 分层抽样 (n=30/档)：full100 完成数热力图", fontsize=14, color=NAVY, pad=12, fontweight="bold")
    for i in range(6):
        for j in range(4):
            v = int(data[i, j])
            den = int(denom[j])
            ax.text(
                j,
                i,
                f"{v}/{den}",
                ha="center",
                va="center",
                color="white" if norm[i, j] > 0.55 else SLATE,
                fontsize=11,
                fontweight="bold",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("完成率", fontsize=10)
    save(fig, "fig_syn_heatmap.png")


def fig_ablation_importance():
    # Importance order from ablation: PGCP > StageNet > PGFA > FACN > RuleNet
    names = ["PGCP", "StageNet", "PGFA", "FACN", "RuleNet"]
    # relative impact score for viz (completion risk on hard maps)
    impact = [95, 88, 72, 45, 8]
    roles = ["廊道红绿灯", "姿态选择", "焦点利他", "并发油门", "方向场(默认OFF)"]
    colors = [CORAL, BLUE, PURPLE, TEAL, MUTED]

    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    y = np.arange(len(names))
    ax.barh(y, impact, color=colors, height=0.62, zorder=3, edgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}\n({r})" for n, r in zip(names, roles)], fontsize=11)
    ax.set_xlabel("对难图完成率的相对重要性（消融排序示意）", fontsize=11)
    ax.set_xlim(0, 110)
    ax.set_title("组件重要性：关掉谁会伤完成率？", fontsize=14, color=NAVY, pad=12, fontweight="bold")
    notes = [
        "SH10/11/12/17 崩溃",
        "SH10=60, SH17=32",
        "SH17 done=20",
        "易图 sim −22.5%",
        "done/sim 不变，仅 wall 增加",
    ]
    for yi, imp, note in zip(y, impact, notes):
        ax.text(imp + 2, yi, note, va="center", fontsize=9.5, color=MUTED)
    ax.invert_yaxis()
    save(fig, "fig_ablation_importance.png")


def fig_ai_role_triad():
    fig, ax = plt.subplots(figsize=(11.0, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("AI 在混合栈中的三重角色", fontsize=15, color=NAVY, pad=8, fontweight="bold")

    boxes = [
        (0.4, 1.2, 3.4, 3.6, BLUE, "StageNet\n姿态选择", "输入 8 维状态\n→ FINAL / APPROACH / CLEAR\n+ 优先级\nASA 几何门控可信度"),
        (4.3, 1.2, 3.4, 3.6, TEAL, "FACN-K\n并发油门", "静态 g in R^10 + 动态 x in R^12\n-> 绝对并发上限 K\nAFA 防抖动\n开阔图抬 K / 密图限流"),
        (8.2, 1.2, 3.4, 3.6, PURPLE, "协议栈\n红绿灯", "PGCP / PGFA / E4…\n故障模式 → 可解释工具\n几何条件触发\n算法保证 VALID"),
    ]
    for x, y, w, h, c, title, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.25",
            facecolor=c, edgecolor="white", linewidth=2, alpha=0.92,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.55, title, ha="center", va="top", fontsize=13, color="white", fontweight="bold")
        ax.text(x + w / 2, y + 1.55, body, ha="center", va="center", fontsize=10, color="white", linespacing=1.45)

    ax.annotate("", xy=(4.2, 3.0), xytext=(3.9, 3.0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=2))
    ax.annotate("", xy=(8.1, 3.0), xytext=(7.8, 3.0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=2))
    ax.text(6.0, 0.45, "正确性由协议保证 · 自适应由小型可审计网络承担 · 几何门控决定何时信任 AI",
            ha="center", fontsize=11, color=SLATE, fontweight="bold")
    save(fig, "fig_ai_role_triad.png")


def fig_evolution():
    stages = [
        ("Baseline", "贪心+时空A*", MUTED),
        ("ECBS", "窗口搜索", AMBER),
        ("Hier", "M0<->ECBS", AMBER),
        ("RL-RH-PP", "优先级学习", PURPLE),
        ("Meeting-RH", "StageNet+FACN", TEAL),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 3.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ax.set_title("方法演进：从完备搜索到可解释混合栈", fontsize=14, color=NAVY, fontweight="bold")
    xs = [0.5, 2.7, 4.9, 7.1, 9.3]
    for i, (x, (name, sub, c)) in enumerate(zip(xs, stages)):
        circ = plt.Circle((x + 0.7, 2.2), 0.55, color=c, alpha=0.9, zorder=3)
        ax.add_patch(circ)
        ax.text(x + 0.7, 2.2, str(i + 1), ha="center", va="center", color="white", fontsize=14, fontweight="bold", zorder=4)
        ax.text(x + 0.7, 1.2, name, ha="center", fontsize=11, color=NAVY, fontweight="bold")
        ax.text(x + 0.7, 0.7, sub, ha="center", fontsize=9, color=MUTED)
        if i < len(xs) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] + 0.15, 2.2),
                xytext=(x + 1.3, 2.2),
                arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=2),
            )
    # metrics strip
    ax.text(
        5.5,
        3.4,
        "VALID 完成率提升  ·  wall 从数百秒到约15s  ·  AI 只学慢变量（姿态 / K）",
        ha="center",
        fontsize=11,
        color=TEAL,
        fontweight="bold",
    )
    save(fig, "fig_evolution.png")


def fig_sh40_kpi():
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.6))
    kpis = [
        ("40/40", "full100 ∧ VALID", TEAL),
        ("1786", "avg sim (步)", BLUE),
        ("13.0s", "avg wall", TEAL),
        ("−6.3s", "vs noFACN wall", AMBER),
    ]
    for ax, (val, label, c) in zip(axes, kpis):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        rect = mpatches.FancyBboxPatch(
            (0.08, 0.15), 0.84, 0.7, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=LIGHT, edgecolor=c, linewidth=2.5,
        )
        ax.add_patch(rect)
        ax.text(0.5, 0.58, val, ha="center", va="center", fontsize=26, color=c, fontweight="bold")
        ax.text(0.5, 0.28, label, ha="center", va="center", fontsize=11, color=MUTED)
    fig.suptitle("SH01–40 Headline KPIs（RRSC + FACN-K）", fontsize=14, color=NAVY, fontweight="bold", y=0.98)
    save(fig, "fig_sh40_kpi.png")


def fig_syn10k_tiers():
    tiers = ["Easy\n3333", "Medium\n3334", "Hard\n3333", "ALL\n10000"]
    full = [3333, 3334, 3317, 9984]
    rates = [100.0, 100.0, 99.52, 99.84]
    walls = [12.2, 11.7, 19.2, 14.4]
    colors = [TEAL, BLUE, AMBER, NAVY]

    fig, ax1 = plt.subplots(figsize=(10.2, 5.0))
    x = np.arange(len(tiers))
    bars = ax1.bar(x - 0.18, rates, width=0.36, color=colors, zorder=3, label="full100 %")
    ax1.set_ylabel("full100 完成率 (%)", fontsize=11)
    ax1.set_ylim(98.5, 100.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers, fontsize=11)
    for b, f, r in zip(bars, full, rates):
        ax1.text(b.get_x() + b.get_width() / 2, r + 0.05, f"{f}\n{r:.2f}%", ha="center", va="bottom", fontsize=9, color=SLATE)

    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, walls, color=CORAL, marker="o", lw=2.2, markersize=8, label="avg wall (s)", zorder=4)
    ax2.set_ylabel("avg wall (s)", fontsize=11, color=CORAL)
    ax2.tick_params(axis="y", labelcolor=CORAL)
    ax2.set_ylim(0, 28)
    for xi, w in zip(x, walls):
        ax2.text(xi + 0.18, w + 1.0, f"{w:.1f}s", ha="center", fontsize=9, color=CORAL, fontweight="bold")

    ax1.set_title("SYN 10k：分层完成率与墙钟", fontsize=14, color=NAVY, pad=12, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True)
    save(fig, "fig_syn10k_tiers.png")


def fig_baseline_table_bars():
    methods = ["PIBT", "M0", "PP", "ECBS", "Hier", "Ours"]
    done = [63.9, 44.6, 32.4, 100, 100, 100]
    colors = [MUTED, MUTED, MUTED, AMBER, AMBER, TEAL]
    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    x = np.arange(len(methods))
    bars = ax.bar(x, done, color=colors, width=0.62, zorder=3)
    ax.set_ylim(0, 115)
    ax.set_ylabel("avg done (/100)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=12)
    ax.set_title("SH01–20：平均完成任务数（官方 100 任务）", fontsize=14, color=NAVY, pad=12, fontweight="bold")
    for b, d in zip(bars, done):
        ax.text(b.get_x() + b.get_width() / 2, d + 2, f"{d:g}", ha="center", fontsize=11, fontweight="bold", color=SLATE)
    ax.axhline(100, color=TEAL, ls="--", lw=1, alpha=0.6)
    save(fig, "fig_done_compare.png")


def fig_facn_effect():
    labels = ["SYN Easy\navg_sim", "SH20\navg_sim", "SH01–40\navg_wall"]
    # FACN effect: easy sim 1140→883 (−22.5%); SH20 860→741; wall −6.3s
    # For wall we show relative improvement as positive seconds saved
    without = [1140, 860, 19.3]
    with_f = [883, 741, 13.0]
    # normalize display: for wall use same units
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.4))
    titles = ["易图吞吐（sim↓更好）", "开阔大车队 SH20", "SH01–40 墙钟"]
    ylabels = ["avg sim", "avg sim", "avg wall (s)"]
    for ax, lab, a, b, t, yl in zip(axes, labels, without, with_f, titles, ylabels):
        xs = [0, 1]
        vals = [a, b]
        cols = [MUTED, TEAL]
        bars = ax.bar(xs, vals, color=cols, width=0.55, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(["无 FACN", "有 FACN"], fontsize=10)
        ax.set_title(t, fontsize=11, color=NAVY, fontweight="bold")
        ax.set_ylabel(yl, fontsize=9)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, f"{v:g}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        delta = (b - a) / a * 100
        ax.text(0.5, max(vals) * 0.55, f"Δ {delta:+.1f}%", ha="center", fontsize=12, color=TEAL if delta < 0 else AMBER, fontweight="bold")
    fig.suptitle("FACN 作用：易图加速吞吐 · 开阔图抬并发 · 整体降墙钟", fontsize=13, color=NAVY, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "fig_facn_effect.png")


def fig_dual_timescale():
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Meeting-RH 双时间尺度", fontsize=14, color=NAVY, fontweight="bold")

    # slow band
    ax.add_patch(mpatches.FancyBboxPatch((0.4, 3.2), 13.2, 2.2, boxstyle="round,pad=0.05,rounding_size=0.2",
                                         facecolor="#DBEAFE", edgecolor=BLUE, lw=1.5))
    ax.text(0.7, 5.05, "SLOW · Meeting（每 H=12 或 stall）", fontsize=12, color=BLUE, fontweight="bold")
    steps = ["StageNet/ASA", "区域准入", "PGCP 改写", "窗内 BFS", "Legalize", "StageContract"]
    for i, st in enumerate(steps):
        x = 0.8 + i * 2.15
        ax.add_patch(mpatches.FancyBboxPatch((x, 3.5), 1.95, 1.2, boxstyle="round,pad=0.03,rounding_size=0.12",
                                             facecolor=BLUE, edgecolor="white", lw=1))
        ax.text(x + 0.97, 4.1, st, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.1, 4.1), xytext=(x + 1.98, 4.1),
                        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))

    # fast band
    ax.add_patch(mpatches.FancyBboxPatch((0.4, 0.5), 13.2, 2.2, boxstyle="round,pad=0.05,rounding_size=0.2",
                                         facecolor="#CCFBF1", edgecolor=TEAL, lw=1.5))
    ax.text(0.7, 2.35, "FAST · Tick 执行（每步）", fontsize=12, color=TEAL, fontweight="bold")
    fsteps = ["路权", "Follow 契约", "Gap 让路", "PGFA", "FACN 门控 K", "Serial 兜底"]
    for i, st in enumerate(fsteps):
        x = 0.8 + i * 2.15
        ax.add_patch(mpatches.FancyBboxPatch((x, 0.8), 1.95, 1.2, boxstyle="round,pad=0.03,rounding_size=0.12",
                                             facecolor=TEAL, edgecolor="white", lw=1))
        ax.text(x + 0.97, 1.4, st, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        if i < len(fsteps) - 1:
            ax.annotate("", xy=(x + 2.1, 1.4), xytext=(x + 1.98, 1.4),
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5))
    save(fig, "fig_dual_timescale.png")


def fig_stall_escalate():
    metrics = ["overall_acc", "hard_recall", "easy_neg_rate"]
    old = [0.959, 0.896, 0.990]
    new = [0.9895, 0.979, 0.995]
    labels = ["整体准确率", "难例召回", "易负例抑制"]
    x = np.arange(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    b1 = ax.bar(x - w / 2, old, w, label="v1", color=MUTED, zorder=3)
    b2 = ax.bar(x + w / 2, new, w, label="v2", color=TEAL, zorder=3)
    ax.set_ylim(0.85, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("指标", fontsize=11)
    ax.set_title("StallEscalateNet v2（Hier 升级时机）训练指标", fontsize=13, color=NAVY, fontweight="bold")
    ax.legend(frameon=True)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                    f"{b.get_height():.3f}", ha="center", fontsize=9, color=SLATE)
    save(fig, "fig_stall_escalate.png")


def fig_stagenet_ablation():
    maps = ["SH10", "SH11", "SH12", "SH17"]
    full = [100, 100, 100, 100]
    no_sn = [60, 100, 100, 32]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(maps))
    w = 0.36
    b1 = ax.bar(x - w / 2, full, w, label="Full (有 StageNet)", color=TEAL, zorder=3)
    b2 = ax.bar(x + w / 2, no_sn, w, label="no_stagenet", color=CORAL, zorder=3)
    ax.set_ylim(0, 120)
    ax.set_ylabel("done (/100)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(maps, fontsize=12)
    ax.set_title("StageNet 消融：难图完成率对比", fontsize=14, color=NAVY, fontweight="bold")
    ax.axhline(100, color=MUTED, ls="--", lw=1, alpha=0.5)
    ax.legend(frameon=True, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{int(b.get_height())}", ha="center", fontsize=10, fontweight="bold", color=SLATE)
    ax.text(0.5, -0.18, "关键掉队：SH10 100→60 · SH17 100→32；其余图多可由 teacher 顶替",
            transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_stagenet_ablation.png")


def fig_protocol_ablation():
    # Hard maps where PGCP/PGFA hurt completion
    maps = ["SH07", "SH10", "SH11", "SH12", "SH17"]
    full = [100, 100, 100, 100, 100]
    no_pgcp = [99, 46, 54, 45, 92]
    no_pgfa = [100, 100, 73, 100, 20]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(maps))
    w = 0.26
    ax.bar(x - w, full, w, label="Full", color=TEAL, zorder=3)
    ax.bar(x, no_pgcp, w, label="no_pgcp", color=CORAL, zorder=3)
    ax.bar(x + w, no_pgfa, w, label="no_pgfa", color=PURPLE, zorder=3)
    ax.set_ylim(0, 125)
    ax.set_ylabel("done (/100)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(maps, fontsize=12)
    ax.set_title("协议消融：PGCP / PGFA 对完成率的影响", fontsize=14, color=NAVY, fontweight="bold")
    ax.legend(frameon=True, ncol=3, loc="upper right")
    ax.axhline(100, color=MUTED, ls="--", lw=1, alpha=0.5)
    for i, (a, b, c) in enumerate(zip(full, no_pgcp, no_pgfa)):
        for dx, v, col in ((-w, a, TEAL), (0, b, CORAL), (w, c, PURPLE)):
            if v < 100:
                ax.text(i + dx, v + 3, str(v), ha="center", fontsize=9, fontweight="bold", color=col)
    save(fig, "fig_protocol_ablation.png")


def fig_facn_ablation_table():
    """Grouped bars: full vs no_facn on SYN easy / SH20 / wall."""
    cats = ["SYN Easy\navg_sim", "SH20\navg_sim", "SYN Easy\navg_wall"]
    full = [883, 741, 11.5]
    nof = [1140, 860, 8.5]
    # For wall, lower without FACN is expected (less compute) - still show
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, full, w, label="Full (有 FACN)", color=TEAL, zorder=3)
    b2 = ax.bar(x + w / 2, nof, w, label="no_facn", color=MUTED, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=11)
    ax.set_title("FACN 消融：吞吐 vs 无油门", fontsize=14, color=NAVY, fontweight="bold")
    ax.legend(frameon=True)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02,
                    f"{b.get_height():g}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.text(0.5, -0.16, "易图 sim 1140→883 (−22.5%)；FACN 主攻吞吐，不是完成率开关",
            transform=ax.transAxes, ha="center", fontsize=10, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_facn_ablation.png")


def main():
    fig_wall_compare()
    fig_completion_heatmap()
    fig_ablation_importance()
    fig_ai_role_triad()
    fig_evolution()
    fig_sh40_kpi()
    fig_syn10k_tiers()
    fig_baseline_table_bars()
    fig_facn_effect()
    fig_dual_timescale()
    fig_stall_escalate()
    fig_stagenet_ablation()
    fig_protocol_ablation()
    fig_facn_ablation_table()
    print("done →", OUT)


if __name__ == "__main__":
    main()

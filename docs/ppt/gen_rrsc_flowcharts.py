# -*- coding: utf-8 -*-
"""Detailed Meeting / inter-meeting RRSC flowcharts for group-meeting PPT."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "group_meeting_figs"
OUT.mkdir(parents=True, exist_ok=True)

for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        path = font_manager.findfont(name, fallback_to_default=False)
        if path and "DejaVu" not in path:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1A365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
CORAL = "#C53030"
AMBER = "#D69E2E"
SLATE = "#1E293B"
MUTED = "#64748B"
LIGHT = "#F7FAFC"
ACCENT = "#EBF4FF"
LINE = "#94A3B8"


def _box(ax, x, y, w, h, text, *, fc=LIGHT, ec=BLUE, ts=8.5, tw=True):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=ts, color=SLATE,
        fontweight="bold" if "\n" not in text or len(text) < 28 else "normal",
        wrap=False, zorder=4, linespacing=1.25,
    )
    return (x + w / 2, y, x + w / 2, y + h)  # cx, bottom, cx, top


def _diamond(ax, x, y, w, h, text, *, fc="#FEF3C7", ec=AMBER, ts=8):
    cx, cy = x + w / 2, y + h / 2
    xs = [cx, x + w, cx, x]
    ys = [y + h, cy, y, cy]
    ax.fill(xs, ys, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=ts, color=SLATE, zorder=4)


def _arrow(ax, x1, y1, x2, y2, text="", color=LINE):
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5),
        zorder=2,
    )
    if text:
        ax.text((x1 + x2) / 2 + 0.08, (y1 + y2) / 2, text,
                fontsize=7, color=MUTED, va="center")


def fig_meeting():
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "会中规划流程（Meeting / 慢时间尺度）",
        fontsize=16, color=NAVY, fontweight="bold", pad=8,
    )
    ax.text(
        6.6, 6.85,
        "触发：周期 H=12 或 stall>=24 / 无进展  ·  目标：签发 StageContract + 短窗 commit，不逐步控车",
        ha="center", fontsize=9.5, color=MUTED,
    )

    # left column triggers / inputs
    _box(ax, 0.25, 5.7, 2.6, 0.85, "触发判定 should_meet?\nH=12 / stall / no_prog", fc=ACCENT, ec=BLUE, ts=8)
    _box(ax, 0.25, 4.55, 2.6, 0.85, "输入全局状态\n位姿/载货/目标/stall\n冲突热/near/streak", fc=LIGHT, ec=NAVY, ts=8)
    _diamond(ax, 0.45, 3.35, 2.2, 0.9, "ASA门控\n(n, near)", ts=8)
    _box(ax, 0.25, 2.15, 1.2, 0.85, "StageNet\nMLP IL", fc="#DBEAFE", ec=BLUE, ts=8)
    _box(ax, 1.55, 2.15, 1.3, 0.85, "teacher\n启发式", fc="#FFEDD5", ec=AMBER, ts=8)
    _box(ax, 0.25, 1.0, 2.6, 0.85, "姿态+优先级\nFINAL/APP/CLEAR + p", fc=ACCENT, ec=TEAL, ts=8)

    _arrow(ax, 1.55, 5.7, 1.55, 5.4)
    _arrow(ax, 1.55, 4.55, 1.55, 4.25)
    _arrow(ax, 1.55, 3.35, 1.55, 3.0)
    ax.text(0.85, 1.95, "网", fontsize=7, color=BLUE, ha="center")
    ax.text(2.2, 1.95, "规则", fontsize=7, color=AMBER, ha="center")
    _arrow(ax, 0.85, 2.15, 1.0, 1.85)
    _arrow(ax, 2.2, 2.15, 2.0, 1.85)

    # main pipeline center-right
    steps = [
        (3.2, 5.55, "1 区域准入 region admit\n软限制 FINAL 密度", TEAL),
        (3.2, 4.45, "2 PGCP / Pad-egress\n争用dest门控·holder", CORAL),
        (3.2, 3.35, "3 窗内优先序时空 BFS\nW=16 (停滞可→28)", BLUE),
        (3.2, 2.25, "4 window repair + legalize\n+ DLO 降抖动", NAVY),
        (3.2, 1.15, "5 签发输出\nStageContract(ttl=16)\nmeet_pri + PathCommit", TEAL),
    ]
    for x, y, t, c in steps:
        _box(ax, x, y, 4.0, 0.9, t, fc=LIGHT, ec=c, ts=8.5)

    for y0, y1 in ((5.55, 5.35), (4.45, 4.25), (3.35, 3.15), (2.25, 2.05)):
        _arrow(ax, 5.2, y0, 5.2, y1)

    # connect left to pipeline
    _arrow(ax, 2.85, 1.4, 3.2, 1.55)
    _arrow(ax, 2.85, 4.9, 3.2, 5.9)

    # right side notes
    _box(
        ax, 7.6, 5.2, 5.2, 1.5,
        "窗内规划要点（会中）\n"
        "· 按优先级串行做短视界时空搜索\n"
        "· 只消 W 内冲突，输出 commit 头\n"
        "· 本拍只取 commit 第一步进入 desired\n"
        "· 不等于每 tick 给单车铺满整窗",
        fc=ACCENT, ec=BLUE, ts=8.2,
    )
    _box(
        ax, 7.6, 3.2, 5.2, 1.7,
        "会中明确不做什么\n"
        "· 不直接输出逐步黑盒动作\n"
        "· 不强制每会重算 FACN（FACN 独立周期）\n"
        "· 不做全视界联合 ECBS\n"
        "· 不按 map-id 硬编码",
        fc="#FEF2F2", ec=CORAL, ts=8.2,
    )
    _box(
        ax, 7.6, 1.1, 5.2, 1.8,
        "会后交接\n"
        "· 广播 StageContract / meet_pri / commits\n"
        "· 返回会间 RRSC tick 循环\n"
        "· TTL 耗尽或下一次 should_meet 再开会\n"
        "· 日常执行：跟契约的一步贪心，而非重开会",
        fc="#ECFDF5", ec=TEAL, ts=8.2,
    )

    ax.text(
        6.6, 0.35,
        "慢变量：姿态 / 优先级 / 短窗 commit   |   正确性：协议+合法化   |   自适应：ASA 选 StageNet 或 teacher",
        ha="center", fontsize=9, color=NAVY, fontweight="bold",
    )
    fig.savefig(OUT / "fig_meeting_flowchart.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_meeting_flowchart.png")


def fig_inter_meeting():
    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title(
        "会间规划流程（RRSC Tick / 快时间尺度）",
        fontsize=16, color=NAVY, fontweight="bold", pad=8,
    )
    ax.text(
        6.6, 6.85,
        "每个仿真秒：全队各定「下一步格子」并同步执行一步  ·  按优先级串行决策，不是先铺完一辆车整窗",
        ha="center", fontsize=9.5, color=MUTED,
    )

    # top band RRSC slogan
    p = FancyBboxPatch(
        (0.3, 5.95), 12.6, 0.55,
        boxstyle="round,pad=0.012,rounding_size=0.08",
        facecolor=NAVY, edgecolor=NAVY, linewidth=1.2, zorder=3,
    )
    ax.add_patch(p)
    ax.text(
        6.6, 6.225,
        "RRSC = Road-rights 路权偏置  →  Stage Contract 跟契约航点  →  Greedy one-step 优先级一步贪心",
        ha="center", va="center", fontsize=9.5, color="white", fontweight="bold", zorder=4,
    )

    # main vertical flow
    y_levels = [5.05, 4.15, 3.25, 2.35, 1.45, 0.55]
    labels = [
        ("A 路权 / 交通引导", "给边权与让行偏置\n(尚未选最终动作)", BLUE),
        ("B 读取 StageContract", "active waypoint / role / pri\nTTL>0 则跟契约", TEAL),
        ("C 每 tick 协议", "Pad-egress · Contested-dest\n必要时改目标/holder", CORAL),
        ("D 优先级排序", "meet_pri 高→低\n预留格/边给高优先级", AMBER),
        ("E 一步贪心 desired", "向航点选下一格\n不抢高优先级预约", BLUE),
        ("F 执行一步 + 记账", "同步迈步 · 更新 streak\nVALID 检查", TEAL),
    ]
    for (title, body, c), y in zip(labels, y_levels):
        _box(ax, 0.35, y, 3.5, 0.75, f"{title}\n{body}", fc=LIGHT, ec=c, ts=7.8)
    for i in range(len(y_levels) - 1):
        _arrow(ax, 2.1, y_levels[i], 2.1, y_levels[i + 1] + 0.75)

    # priority loop detail
    _box(
        ax, 4.2, 3.6, 4.3, 2.7,
        "一步贪心内部（对每辆车）\n"
        "1. 取契约航点 target\n"
        "2. 邻居+等待 打分（距航点+路权）\n"
        "3. 禁止进入高优先级已预约格\n"
        "4. 禁止反向边交换 (swap)\n"
        "5. 选最优下一格 → 写入预约表\n"
        "6. 下一辆低优先级车继续\n"
        "→ 全部定完后本 tick 一起执行",
        fc=ACCENT, ec=BLUE, ts=8.3,
    )

    # side events
    _box(
        ax, 8.8, 4.55, 4.0, 1.75,
        "并行事件修补（同 tick）\n"
        "· Gap 让路（低优先级）\n"
        "· PGFA 破互让活锁\n"
        "· FACN maybe_update\n"
        "  (PERIOD=24/TTL/相位/事件)\n"
        "  独立于 Meeting",
        fc="#ECFDF5", ec=TEAL, ts=8,
    )
    _box(
        ax, 8.8, 2.55, 4.0, 1.7,
        "Failsafe\n"
        "· 稠密/末局 → Serial\n"
        "  合法单步串行恢复\n"
        "· 不瞬移、保 VALID\n"
        "· 可能抬升 sim/wall",
        fc="#FEF2F2", ec=CORAL, ts=8,
    )
    _box(
        ax, 4.2, 0.45, 8.6, 1.8,
        "与「第一种方案」的差别\n"
        "第一种：按车把整段时间窗规划完再排下一辆 → 信息易过期、优先级锁死、墙钟贵。\n"
        "RRSC 会间：每秒全队各规划一步（优先级串行决策 + 同步执行）；多步只留在会中短窗 commit。\n"
        "循环：若 should_meet → 进入会中流程；否则继续下一 tick。",
        fc="#FFFBEB", ec=AMBER, ts=8.2,
    )

    fig.savefig(OUT / "fig_inter_meeting_flowchart.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_inter_meeting_flowchart.png")


def main():
    fig_meeting()
    fig_inter_meeting()


if __name__ == "__main__":
    main()

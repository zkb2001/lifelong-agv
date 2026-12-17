# -*- coding: utf-8 -*-
"""~20-page Chinese group-meeting PPT for MioVerse / Lifelong MAPD hybrid stack.
Emphasizes figures, tables, and the role of AI.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / "group_meeting_figs"
IMG = ROOT / "generateimage" / "mioverse-conf-ppt" / "zh"
PAPER = ROOT / "docs" / "paper" / "figures"
REPORT = ROOT / "docs" / "project_report_figs"
COMPARE = ROOT / "ml_research" / "results" / "coord_custom_ai" / "compare_100" / "figures"

SW, SH = Inches(13.333), Inches(7.5)
ML, MR = Inches(0.4), Inches(0.4)
CW = SW - ML - MR
CT = Inches(0.88)

NAVY = RGBColor(0x1A, 0x36, 0x5D)
BLUE = RGBColor(0x2B, 0x6C, 0xB0)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x4A, 0x55, 0x68)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF7, 0xFA, 0xFC)
LINE = RGBColor(0xCB, 0xD5, 0xE0)
ACCENT = RGBColor(0xEB, 0xF4, 0xFF)
TEAL = RGBColor(0x0D, 0x94, 0x88)
CORAL = RGBColor(0xC5, 0x30, 0x30)
AMBER = RGBColor(0xD6, 0x9E, 0x2E)


def F(run, size=11, bold=False, color=SLATE):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = "Microsoft YaHei"
    rPr = run._r.get_or_add_rPr()
    from lxml import etree
    ea = rPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    if ea is None:
        ea = etree.SubElement(rPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    ea.set("typeface", "Microsoft YaHei")


def bg(s):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    sh.fill.solid()
    sh.fill.fore_color.rgb = WHITE
    sh.line.fill.background()
    el = sh._element
    t = s.shapes._spTree
    t.remove(el)
    t.insert(2, el)


def bar(s):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(0.06))
    sh.fill.solid()
    sh.fill.fore_color.rgb = BLUE
    sh.line.fill.background()
    # left accent strip
    sh2 = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.08), SH)
    sh2.fill.solid()
    sh2.fill.fore_color.rgb = TEAL
    sh2.line.fill.background()


def foot(s, i, n):
    b = s.shapes.add_textbox(ML, SH - Inches(0.28), Inches(10), Inches(0.22))
    r = b.text_frame.paragraphs[0].add_run()
    r.text = "MioVerse · Lifelong MAPD Hybrid · 组会汇报"
    F(r, 8, False, MUTED)
    b2 = s.shapes.add_textbox(SW - MR - Inches(1.1), SH - Inches(0.28), Inches(1.1), Inches(0.22))
    p = b2.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r2 = p.add_run()
    r2.text = f"{i}/{n}"
    F(r2, 8, False, MUTED)


def title(s, main, sub=None):
    box = s.shapes.add_textbox(ML, Inches(0.12), CW, Inches(0.36))
    r = box.text_frame.paragraphs[0].add_run()
    r.text = main
    F(r, 20, True, NAVY)
    if sub:
        box2 = s.shapes.add_textbox(ML, Inches(0.48), CW, Inches(0.28))
        r2 = box2.text_frame.paragraphs[0].add_run()
        r2.text = sub
        F(r2, 10, False, MUTED)
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, ML, Inches(0.78), Inches(1.15), Inches(0.03))
    ln.fill.solid()
    ln.fill.fore_color.rgb = TEAL
    ln.line.fill.background()


def tx(s, l, t, w, h, text, size=11, bold=False, color=SLATE, align=PP_ALIGN.LEFT):
    box = s.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    F(r, size, bold, color)


def bullets(s, l, t, w, h, items, size=11, spacing=4):
    box = s.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        if item.startswith("**") and "**" in item[2:]:
            end = item.index("**", 2)
            r = p.add_run()
            r.text = "• " + item[2:end]
            F(r, size, True, SLATE)
            rest = item[end + 2:]
            if rest:
                r2 = p.add_run()
                r2.text = rest
                F(r2, size, False, SLATE)
        else:
            r = p.add_run()
            r.text = "• " + item
            F(r, size, False, SLATE)


def card(s, l, t, w, h, fill=LIGHT):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = LINE
    sh.line.width = Pt(0.75)
    return sh


def table(s, l, t, w, h, headers, rows, fs=10, highlight_last=False):
    nr, nc = 1 + len(rows), len(headers)
    shape = s.shapes.add_table(nr, nc, l, t, w, h)
    tbl = shape.table
    cw = int(w / nc)
    for c in range(nc):
        tbl.columns[c].width = cw

    def cell(ci, ri, text, header=False, emph=False):
        c = tbl.cell(ri, ci)
        c.text = ""
        tf = c.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(text)
        F(r, fs, header or emph, WHITE if header else (TEAL if emph else SLATE))
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid()
        if header:
            c.fill.fore_color.rgb = NAVY
        elif emph:
            c.fill.fore_color.rgb = ACCENT
        else:
            c.fill.fore_color.rgb = LIGHT if ri % 2 == 0 else WHITE

    for j, h_ in enumerate(headers):
        cell(j, 0, h_, True)
    for i, row in enumerate(rows):
        emph = highlight_last and i == len(rows) - 1
        for j, v in enumerate(row):
            cell(j, i + 1, v, False, emph)


def first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    return paths[0]


def fit(s, path: Path, l, t, mw, mh):
    if not path.exists():
        card(s, l, t, mw, mh)
        tx(s, l, t + mh / 2 - Inches(0.15), mw, Inches(0.3), f"[缺图] {path.name}", 10, False, MUTED, PP_ALIGN.CENTER)
        return
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    if ar >= mw / mh:
        w, h = mw, mw / ar
    else:
        h, w = mh, mh * ar
    s.shapes.add_picture(str(path), l + (mw - w) / 2, t + (mh - h) / 2, width=w, height=h)


def news(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg(s)
    bar(s)
    return s


# ---------------- slides ----------------

def s_cover(s):
    # hero band
    hero = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.6), SW, Inches(3.6))
    hero.fill.solid()
    hero.fill.fore_color.rgb = NAVY
    hero.line.fill.background()
    tx(s, Inches(0.8), Inches(1.9), Inches(11.7), Inches(0.4),
       "组会技术汇报 · Lifelong Multi-Agent Pickup-and-Delivery", 14, False, RGBColor(0x90, 0xCD, 0xF4), PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(2.5), Inches(11.7), Inches(1.1),
       "Meeting-RH 混合栈：可解释 AI 驱动的仓储多机协同", 28, True, WHITE, PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(3.8), Inches(11.7), Inches(0.5),
       "StageNet 姿态 · FACN 并发油门 · 几何门控协议 · VALID 全程保证", 14, False, RGBColor(0xE2, 0xE8, 0xF0), PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(4.5), Inches(11.7), Inches(0.4),
       "SH01–40：40/40 VALID  ·  SYN10k：9984/10000  ·  wall ≈ 13–15s", 13, True, RGBColor(0x4F, 0xD1, 0xC5), PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(5.6), Inches(11.7), Inches(0.35),
       "约 20 页 · 重点：技术考量 · AI 作用 · 实验证据", 12, False, MUTED, PP_ALIGN.CENTER)


def s_outline(s):
    title(s, "汇报大纲", "问题 → 方法 → AI → 实验 → 展望")
    items = [
        ("01", "问题与场景", "Lifelong MAPD / 约束 / VALID"),
        ("02", "为何难", "吞吐 × 廊道 × 在线算力"),
        ("03", "方法总览", "Meeting-RH 混合栈与演进"),
        ("04", "AI + 消融", "模块讲解后立即对照消融"),
        ("05", "实验结果", "SH01–40 · SYN10k 泛化"),
        ("06", "总结展望", "局限 · 下一步 · Takeaways"),
    ]
    for i, (a, b, c) in enumerate(items):
        r, cidx = divmod(i, 3)
        l = ML + cidx * Inches(4.2)
        t = CT + r * Inches(2.7)
        card(s, l, t, Inches(4.0), Inches(2.4), ACCENT if i % 2 == 0 else LIGHT)
        tx(s, l + Inches(0.25), t + Inches(0.35), Inches(3.5), Inches(0.5), a, 28, True, TEAL)
        tx(s, l + Inches(0.25), t + Inches(1.05), Inches(3.5), Inches(0.4), b, 16, True, NAVY)
        tx(s, l + Inches(0.25), t + Inches(1.55), Inches(3.5), Inches(0.5), c, 12, False, MUTED)


def s_problem(s):
    title(s, "01 问题定义：Lifelong MAPD", "持续任务流下的多 AGV 取卸货 + 无碰路径")
    # left cards
    cards = [
        ("场景", "约 20×20m 网格仓储\n12–30 台 AGV · ~100 任务流\n6 取货站 / 16 卸货口"),
        ("目标", "最大化吞吐（done / full100）\n最小化 sim 与 wall\n全程 VALID（无冲突）"),
        ("与 MAPF 区别", "目标随任务流持续更新\n无法一次离线求最优\n必须周期再协调"),
    ]
    for i, (h, d) in enumerate(cards):
        t = CT + i * Inches(1.85)
        card(s, ML, t, Inches(5.8), Inches(1.7), LIGHT)
        tx(s, ML + Inches(0.25), t + Inches(0.25), Inches(5.3), Inches(0.35), h, 14, True, BLUE)
        tx(s, ML + Inches(0.25), t + Inches(0.7), Inches(5.3), Inches(0.85), d, 12, False, SLATE)
    # right image or map gallery
    fit(
        s,
        first_existing(REPORT / "SH01-20_overview.png", PAPER / "fig1_overview_zh.jpg", IMG / "zh-fig-overview.jpg"),
        ML + Inches(6.1),
        CT,
        Inches(6.3),
        Inches(5.5),
    )


def s_rules(s):
    title(s, "运行约束与 VALID 标准", "硬约束全部满足才算有效轨迹")
    headers = ["类别", "规则", "含义"]
    rows = [
        ["运动学", "正交移动；±90°/180° 转向；移/转/装/卸/等待=1 步", "动作合法"],
        ["运载", "单车一货；取货 FIFO；每站每秒至多一车取货", "任务语义"],
        ["冲突", "Vertex 同格 / Swap 对换 → 非法", "VALID=否"],
        ["完成", "done=正确卸货数；full100=全部完成", "主指标"],
        ["效率", "sim=末任务完成时刻；wall=求解墙钟", "次指标"],
    ]
    table(s, ML, CT, CW, Inches(4.0), headers, rows, fs=11)
    card(s, ML, Inches(5.2), CW, Inches(1.5), ACCENT)
    bullets(s, ML + Inches(0.2), Inches(5.35), CW - Inches(0.4), Inches(1.25), [
        "**竞赛评分启示**：自动评测看交付与冲突；专家评测中 AI/LLM 应用权重高 → 可解释 AI 是硬需求。",
        "**本文立场**：所有对比均要求 VALID；无效轨迹上的「更快 sim」不计入更优。",
    ], 12, 6)


def s_hard(s):
    title(s, "02 核心难点：四者冲突", "吞吐 · 正确性 · 异构几何 · 在线算力")
    cols = [
        ("容量-1 廊道", "同卸货点 / deg≤2 喉道对顶是结构性死锁源，不是加边权就能消掉的噪声。", CORAL),
        ("异构场景", "开阔大车队要抬并发；高密迷宫要限流——单一静态 K 必然顾此失彼。", AMBER),
        ("终身任务流", "必须双时间尺度：慢变量周期协商，快冲突 tick 级修补。", BLUE),
        ("可解释性", "端到端黑盒难审计「谁进廊、允许多少车忙」——需要可命名决策变量。", TEAL),
    ]
    for i, (h, d, c) in enumerate(cols):
        l = ML + (i % 2) * Inches(6.35)
        t = CT + (i // 2) * Inches(2.75)
        card(s, l, t, Inches(6.15), Inches(2.5), LIGHT)
        badge = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l + Inches(0.2), t + Inches(0.25), Inches(2.4), Inches(0.45))
        badge.fill.solid()
        badge.fill.fore_color.rgb = c
        badge.line.fill.background()
        tx(s, l + Inches(0.2), t + Inches(0.3), Inches(2.4), Inches(0.35), h, 12, True, WHITE, PP_ALIGN.CENTER)
        tx(s, l + Inches(0.25), t + Inches(0.95), Inches(5.6), Inches(1.3), d, 13, False, SLATE)


def s_related(s):
    title(s, "相关方法缺口", "完备搜索稳但慢 · 反应式快但不稳 · 缺「姿态/油门」学习")
    headers = ["方法", "机制", "对本问题的缺口"]
    rows = [
        ["ECBS / CBS", "冲突拆分 + 窗内搜索", "完成率高，墙钟数百秒"],
        ["PIBT", "优先级继承反应式", "可扩展，窄廊/死胡同脆弱"],
        ["RHCR", "滚动窗重规划", "窗内仍贵；无显式姿态/K"],
        ["Hier(M0↔ECBS)", "易图快路径 / 难图升级", "full100 高，wall 700–1000s"],
        ["纯端到端 RL", "逐步策略", "难保证 VALID / 难审计"],
    ]
    table(s, ML, CT, CW, Inches(4.3), headers, rows, fs=11)
    card(s, ML, Inches(5.5), CW, Inches(1.2), ACCENT)
    tx(s, ML + Inches(0.25), Inches(5.7), CW - Inches(0.5), Inches(0.85),
       "设计映射：协议保正确性 · 小网络学慢变量（姿态 / 并发 K）· 几何门控决定何时信任 AI · 冲突修补保持算法化。",
       13, True, NAVY)


def s_evolution(s):
    title(s, "03 方法演进", "从基线到 Meeting-RH + StageNet + FACN")
    fit(s, FIG / "fig_evolution.png", ML, CT, CW, Inches(3.6))
    headers = ["阶段", "核心思路", "结果特征"]
    rows = [
        ["Baseline / M0", "贪心指派 + 时空 A*", "VALID 但完成率低 / wall 重"],
        ["ECBS / Hier", "完备或半完备搜索", "full100，wall 543–1032s"],
        ["Meeting-RH + AI", "慢协商 + 快修补 + 可审计网", "40/40，wall ≈ 13s"],
    ]
    table(s, ML, Inches(4.7), CW, Inches(2.0), headers, rows, fs=11, highlight_last=True)


def s_overview(s):
    title(s, "系统总览：Meeting-RH / RRSC", "几何门控 → 会议协商 → Tick 执行；FACN 反馈调节 K")
    fit(
        s,
        first_existing(IMG / "zh-fig-overview.jpg", PAPER / "fig1_overview_zh.jpg", REPORT / "fig_arch_stack.png"),
        ML,
        CT,
        Inches(8.0),
        Inches(5.6),
    )
    bullets(s, ML + Inches(8.2), CT + Inches(0.2), Inches(4.3), Inches(5.3), [
        "**RRSC**：路权 → Stage Contract → 优先贪心 tick",
        "**慢变量**：姿态 / 优先级 / 并发 K",
        "**快修补**：Gap / PGFA / Serial",
        "**无 map-id 硬编码**：门控只用几何与状态",
        "**默认 OFF**：RuleNet / 大 Transformer（消融证明不必要）",
    ], 12, 10)


def s_dual(s):
    title(s, "双时间尺度：慢协商 · 快执行", "Meeting 每 H=12（或 stall）· Tick 每步")
    fit(s, FIG / "fig_dual_timescale.png", ML, CT - Inches(0.05), CW, Inches(4.0))
    headers = ["尺度", "触发", "决策内容", "输出"]
    rows = [
        ["SLOW", "H=12 / stall≥24", "姿态、窗宽 W、区域准入", "StageContract(ttl=16)"],
        ["FAST", "每 tick", "路权、让路、K 门控", "合法一步动作"],
        ["FAILSAFE", "稠密死局", "Serial 单步恢复", "无瞬移保证 VALID"],
    ]
    table(s, ML, Inches(5.0), CW, Inches(1.85), headers, rows, fs=11)


def s_meeting_flow(s):
    title(s, "会中规划详图（Meeting）", "慢变量协商：ASA→姿态→协议改写→短窗BFS→签发契约")
    fit(s, FIG / "fig_meeting_flowchart.png", ML, CT - Inches(0.05), CW, Inches(5.9))


def s_inter_meeting_flow(s):
    title(s, "会间规划详图（RRSC Tick）", "每秒：全队按优先级各定一步并同步执行（非单车整窗）")
    fit(s, FIG / "fig_inter_meeting_flowchart.png", ML, CT - Inches(0.05), CW, Inches(5.9))


def s_protocols(s):
    title(s, "协议工具栈：故障 → 可解释工具", "本页下半：PGCP / PGFA 消融对照")
    fit(
        s,
        first_existing(IMG / "zh-protocol-toolbox.jpg", IMG / "zh-fig-protocols.jpg"),
        ML,
        CT,
        Inches(6.2),
        Inches(2.9),
    )
    headers = ["工具", "针对故障"]
    rows = [
        ["PGCP / Pad egress", "同 pad 对顶"],
        ["PGFA", "互让活锁"],
        ["FG-CEBI / E4", "卸后占喉"],
        ["Serial recovery", "稠密死局"],
    ]
    table(s, ML + Inches(6.4), CT, Inches(5.9), Inches(2.9), headers, rows, fs=11)
    fit(s, FIG / "fig_protocol_ablation.png", ML, Inches(4.0), Inches(7.4), Inches(2.9))
    card(s, ML + Inches(7.55), Inches(4.0), Inches(4.85), Inches(2.9), ACCENT)
    bullets(s, ML + Inches(7.7), Inches(4.2), Inches(4.55), Inches(2.55), [
        "**PGCP**：SH10/11/12 完成率崩",
        "**PGFA**：SH17 done 100→20",
        "**结论**：协议是完成率护栏",
        "与 AI 分工：协议保 VALID，网络管自适应",
    ], 12, 6)


def s_ai_role(s):
    title(s, "04 AI 的作用：姿态 / 油门 / 红绿灯", "后续每页：模块讲解 + 同页/下页消融对照")
    fit(s, FIG / "fig_ai_role_triad.png", ML, CT, CW, Inches(5.0))
    tx(s, ML, Inches(6.15), CW, Inches(0.45),
       "关键原则：AI 只负责慢变量自适应；碰撞修复与 VALID 仍由算法与协议保证。",
       12, True, NAVY, PP_ALIGN.CENTER)


def s_stagenet(s):
    title(s, "StageNet + ASA：姿态选择", "左：结构与职责 · 右：同页消融（Full vs no_stagenet）")
    fit(
        s,
        first_existing(IMG / "zh-fig-stagenet.jpg", PAPER / "fig3_stagenet_zh.jpg", IMG / "zh-stagenet-arch.jpg"),
        ML,
        CT,
        Inches(6.4),
        Inches(3.35),
    )
    card(s, ML + Inches(6.6), CT, Inches(5.7), Inches(3.35), LIGHT)
    bullets(s, ML + Inches(6.8), CT + Inches(0.2), Inches(5.3), Inches(3.0), [
        "**学什么**：FINAL / APPROACH / CLEAR + 优先级",
        "**网络**：MLP IL，8→64→64",
        "**ASA**：几何门控，net↔teacher 切换",
        "**边界**：只选姿态，不输出逐步动作",
        "**为何需要 AI**：手写规则难覆盖异构廊道进廊时机",
    ], 12, 7)
    # same-page ablation
    fit(s, FIG / "fig_stagenet_ablation.png", ML, Inches(4.45), Inches(7.0), Inches(2.45))
    headers = ["地图", "Full", "no_stagenet", "解读"]
    rows = [
        ["SH10", "100", "60*", "窄廊同 dest，必需"],
        ["SH17", "100", "32*", "最难图，姿态崩溃"],
        ["多数易图", "100", "100", "teacher 可顶替"],
    ]
    table(s, ML + Inches(7.15), Inches(4.45), Inches(5.15), Inches(2.45), headers, rows, fs=10)


def s_stagenet_ablation_note(s):
    """Dedicated follow-up page reinforcing StageNet ablation + RuleNet contrast."""
    title(s, "StageNet 消融细读 · 对照 RuleNet", "紧随上一页：谁真正贡献完成率？")
    fit(s, FIG / "fig_stagenet_ablation.png", ML, CT, Inches(6.8), Inches(3.6))
    headers = ["变体", "done/sim", "结论"]
    rows = [
        ["Full", "难图 100/100", "基准"],
        ["no_stagenet", "SH10=60, SH17=32", "完成率敏感"],
        ["no_rulenet", "与 Full 完全一致", "不贡献完成/质量"],
        ["no_ai ≈ no_stagenet", "瓶颈在 StageNet", "RuleNet 可默认 OFF"],
    ]
    table(s, ML + Inches(7.0), CT, Inches(5.3), Inches(3.6), headers, rows, fs=11)
    card(s, ML, Inches(4.9), CW, Inches(1.8), ACCENT)
    bullets(s, ML + Inches(0.25), Inches(5.1), CW - Inches(0.5), Inches(1.5), [
        "**Takeaway**：StageNet 是「难图完成率」开关；RuleNet 只增加 wall，故生产默认关闭。",
        "**ASA 的价值**：在易图/小车队切回 teacher，避免网络噪声；消融掉队集中在几何困难图。",
    ], 13, 8)


def s_facn(s):
    title(s, "FACN + AFA：运营并发油门", "左：结构 · 右/下：同页消融（吞吐杠杆，非完成率开关）")
    fit(
        s,
        first_existing(IMG / "zh-fig-facn.jpg", PAPER / "fig4_facn_zh.jpg", IMG / "zh-facn-arch.jpg"),
        ML,
        CT,
        Inches(6.3),
        Inches(3.2),
    )
    card(s, ML + Inches(6.5), CT, Inches(5.8), Inches(3.2), LIGHT)
    bullets(s, ML + Inches(6.7), CT + Inches(0.2), Inches(5.4), Inches(2.9), [
        "**学什么**：绝对并发上限 K（claim 阀门）",
        "**不学什么**：不选「哪几辆车」",
        "**输入**：静态 g∈R^10 + 动态 x∈R^12",
        "**AFA**：喉道占用 / 同 dest / stall 防抖动",
        "**分工**：开阔图抬 K，密图可限流",
    ], 12, 6)
    fit(s, FIG / "fig_facn_effect.png", ML, Inches(4.35), Inches(7.6), Inches(2.55))
    headers = ["对照", "指标", "Full", "no_facn", "Δ"]
    rows = [
        ["SYN Easy", "avg_sim", "883", "1140", "−22.5%"],
        ["SH20", "avg_sim", "741", "860", "吞吐↑"],
        ["SH01–40", "avg_wall", "13.0s", "~19.3s", "−6.3s"],
    ]
    table(s, ML + Inches(7.75), Inches(4.35), Inches(4.65), Inches(2.55), headers, rows, fs=10)


def s_facn_ablation_note(s):
    """Next-page reinforcement for FACN ablation vs Serial."""
    title(s, "FACN 消融细读 · 对照 Serial", "紧随上一页：油门管吞吐，Serial 管稠密完成率")
    fit(s, FIG / "fig_facn_ablation.png", ML, CT, Inches(6.8), Inches(3.5))
    headers = ["变体", "主影响", "证据"]
    rows = [
        ["no_facn", "易图 sim 变差", "883→1140 (−22.5%)"],
        ["no_facn", "开阔图吞吐↓", "SH20 741→860"],
        ["no_serial", "稠密完成率↓", "SH17 ~99→80"],
        ["no_facn_no_serial", "双重损伤", "另掉 SH39"],
    ]
    table(s, ML + Inches(7.0), CT, Inches(5.3), Inches(3.5), headers, rows, fs=11)
    card(s, ML, Inches(4.8), CW, Inches(1.9), ACCENT)
    bullets(s, ML + Inches(0.25), Inches(5.0), CW - Inches(0.5), Inches(1.6), [
        "**分工结论**：FACN = 吞吐/墙钟油门；Serial = 病理稠密图的完成率兜底；二者不可互相替代。",
        "**汇报口径**：不要宣称「FACN 全局 avg_sim −5.8%」；应强调易图与开阔车队上的可复现增益。",
    ], 13, 8)


def s_baseline(s):
    title(s, "05 实验：SH01–20 经典基线对比", "同 VALID 全完成，墙钟低 35–70×")
    headers = ["方法", "full100", "VALID", "avg_done", "avg_sim", "avg_wall"]
    rows = [
        ["PIBT", "8/20", "20/20", "63.9", "62811", "40.5s"],
        ["M0", "4/20", "20/20", "44.6", "942†", "1478s"],
        ["PP", "1/20", "7/20", "32.4", "848†", "1716s"],
        ["ECBS", "20/20", "20/20", "100", "7364", "543s"],
        ["Hier", "20/20", "20/20", "100", "4018", "1032s"],
        ["Ours", "20/20", "20/20", "100", "2404", "15.4s"],
    ]
    table(s, ML, CT, Inches(7.4), Inches(4.0), headers, rows, fs=11, highlight_last=True)
    fit(s, FIG / "fig_wall_compare.png", ML + Inches(7.55), CT, Inches(5.0), Inches(4.0))
    tx(s, ML, Inches(6.2), CW, Inches(0.4),
       "† 未完成图的 sim 不可直接比较为「更快」。Punchline：与 ECBS/Hier 同完成，wall 从数百秒降到 ~15s。",
       11, False, MUTED)


def s_sh40(s):
    title(s, "SH01–40 Headline：40/40 VALID", "RRSC + FACN-K 当前主栈")
    fit(s, FIG / "fig_sh40_kpi.png", ML, CT, CW, Inches(2.6))
    fit(s, FIG / "fig_done_compare.png", ML, Inches(3.6), Inches(6.3), Inches(3.2))
    card(s, ML + Inches(6.5), Inches(3.6), Inches(5.9), Inches(3.2), ACCENT)
    bullets(s, ML + Inches(6.7), Inches(3.8), Inches(5.5), Inches(2.9), [
        "**40/40** full100 ∧ VALID",
        "**avg_sim 1786** · **avg_wall 13.0s**",
        "相对无 FACN：34/40 更快，avg_wall −6.3s",
        "SH17 仍是稠密尾部难点（serial 兜底）",
        "SH20 体现 FACN 开阔图抬并发价值",
    ], 13, 8)


def s_syn10k(s):
    title(s, "SYN 10k 泛化 + 分层抽样对照", "9984/10000 full100 · 分层 90/90 压倒经典搜索")
    fit(s, FIG / "fig_syn10k_tiers.png", ML, CT, Inches(6.5), Inches(3.5))
    fit(s, FIG / "fig_syn_heatmap.png", ML + Inches(6.6), CT, Inches(5.8), Inches(3.5))
    headers = ["方法", "Easy", "Mid", "Hard", "ALL(90)"]
    rows = [
        ["PIBT", "1/30", "0/30", "0/30", "1/90"],
        ["ECBS", "17/30", "9/30", "1/30", "27/90"],
        ["Hier", "8/30", "10/30", "3/30", "21/90"],
        ["Ours", "30/30", "30/30", "30/30", "90/90"],
    ]
    table(s, ML, Inches(4.75), CW, Inches(2.15), headers, rows, fs=11, highlight_last=True)


def s_ablation(s):
    title(s, "消融总览：关掉谁会伤什么？", "承接上面各模块同页消融 · 重要性排序一图读懂")
    fit(s, FIG / "fig_ablation_importance.png", ML, CT, Inches(7.0), Inches(5.5))
    headers = ["移除", "伤什么", "证据页"]
    rows = [
        ["PGCP", "完成率", "协议页"],
        ["StageNet", "难图完成率", "StageNet 页"],
        ["PGFA", "完成率/sim", "协议页"],
        ["FACN", "吞吐/wall", "FACN 页"],
        ["Serial", "稠密完成率", "FACN 细读"],
        ["RuleNet", "仅 wall↑", "StageNet 细读"],
    ]
    table(s, ML + Inches(7.2), CT, Inches(5.2), Inches(5.5), headers, rows, fs=11)


def s_ai_summary(s):
    title(s, "AI 贡献一览（含消融证据列）", "学什么 / 不学什么 / 消融证明了什么")
    headers = ["模块", "学什么", "门控", "消融证据"]
    rows = [
        ["StageNet", "姿态+优先级", "ASA", "SH10/17 完成率崩"],
        ["FACN-K", "并发上限 K", "AFA", "易图 sim −22.5%"],
        ["StallEscalate", "升级时机", "Hier 分支", "acc 0.990 / recall 0.979"],
        ["协议栈", "—（不学）", "几何触发", "PGCP/PGFA 掉完成率"],
        ["RuleNet", "方向场", "默认 OFF", "done/sim 不变"],
        ["MCP/LLM", "解释面", "非主环", "专家评测表面"],
    ]
    table(s, ML, CT, CW, Inches(4.2), headers, rows, fs=11)
    fit(s, FIG / "fig_stall_escalate.png", ML, Inches(4.55), Inches(6.0), Inches(2.25))
    card(s, ML + Inches(6.2), Inches(4.55), Inches(6.1), Inches(2.25), ACCENT)
    bullets(s, ML + Inches(6.4), Inches(4.75), Inches(5.7), Inches(1.95), [
        "**叙事收束**：每个 AI/协议模块都有 leave-one-out 对照。",
        "**可审计**：评委可问「关掉 X 会怎样」——上表直接回答。",
        "**下一步实验页**：把混合栈放到经典基线与 SYN10k 上比。",
    ], 12, 6)


def s_demo(s):
    title(s, "系统闭环与演示路径", "编辑场景 → 求解 → VALID → 可视化 / MCP 解释")
    steps = [
        ("1", "场景", "map editor / data CSV / SH_custom"),
        ("2", "求解", "greed_coop_mcts · policy=rrsc"),
        ("3", "校验", "运动学·FIFO·冲突 VALID"),
        ("4", "可视化", "Pygame / MP4 render"),
        ("5", "评测", "SH01–40 · SYN10k · 消融"),
        ("6", "解释", "MCP calculate 工具面"),
    ]
    for i, (n, h, d) in enumerate(steps):
        l = ML + (i % 3) * Inches(4.2)
        t = CT + (i // 3) * Inches(2.7)
        card(s, l, t, Inches(4.0), Inches(2.4), ACCENT if i % 2 == 0 else LIGHT)
        tx(s, l + Inches(0.25), t + Inches(0.35), Inches(0.7), Inches(0.5), n, 28, True, TEAL)
        tx(s, l + Inches(1.1), t + Inches(0.45), Inches(2.6), Inches(0.4), h, 16, True, NAVY)
        tx(s, l + Inches(0.25), t + Inches(1.2), Inches(3.5), Inches(0.9), d, 13, False, SLATE)


def s_limit(s):
    title(s, "06 局限与下一步", "诚实边界 + 可执行 roadmap")
    left = [
        "**不完全完备**：有界窗 + 启发 + serial，非 CBS 完备",
        "**SH17 类尾部**：serial 抬升 sim/wall",
        "**FACN 泛化**：跨地图族 held-out 仍有限",
        "**协议维护成本**：工具交互需持续治理",
        "**对照规模**：全量 10k 上 ECBS/Hier 仍过贵",
    ]
    right = [
        "**降 SH17 serial 成本**",
        "**更强 held-out 并发学习**",
        "**更紧 anytime 窗搜索（LNS/RHCR 风）**",
        "**更丰富动力学 / 更大车队**",
        "**多样本种子与更长任务流**",
    ]
    card(s, ML, CT, Inches(6.1), Inches(5.5), LIGHT)
    tx(s, ML + Inches(0.25), CT + Inches(0.25), Inches(5.6), Inches(0.4), "当前局限", 16, True, CORAL)
    bullets(s, ML + Inches(0.25), CT + Inches(0.9), Inches(5.6), Inches(4.3), left, 13, 10)
    card(s, ML + Inches(6.4), CT, Inches(6.1), Inches(5.5), ACCENT)
    tx(s, ML + Inches(6.65), CT + Inches(0.25), Inches(5.6), Inches(0.4), "下一步", 16, True, TEAL)
    bullets(s, ML + Inches(6.65), CT + Inches(0.9), Inches(5.6), Inches(4.3), right, 13, 10)


def s_takeaways(s):
    title(s, "Takeaways", "三句话带走")
    points = [
        ("1", "混合优于极端", "纯搜索太慢，纯反应式太脆，纯 RL 难 VALID。协议保正确，小网络学慢变量。"),
        ("2", "AI 要可审计", "StageNet=姿态，FACN=油门，ASA/AFA=门控。关掉谁、伤哪里，消融可指认。"),
        ("3", "证据扎实", "SH01–40 全 VALID；SYN10k 99.84%；同完成下 wall 比 ECBS/Hier 低数十倍。"),
    ]
    for i, (n, h, d) in enumerate(points):
        t = CT + i * Inches(1.85)
        card(s, ML, t, CW, Inches(1.7), ACCENT if i % 2 == 0 else LIGHT)
        tx(s, ML + Inches(0.3), t + Inches(0.45), Inches(0.8), Inches(0.7), n, 32, True, TEAL)
        tx(s, ML + Inches(1.3), t + Inches(0.3), Inches(11.0), Inches(0.4), h, 18, True, NAVY)
        tx(s, ML + Inches(1.3), t + Inches(0.85), Inches(11.0), Inches(0.6), d, 13, False, SLATE)


def s_qa(s):
    hero = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(2.0), SW, Inches(3.2))
    hero.fill.solid()
    hero.fill.fore_color.rgb = NAVY
    hero.line.fill.background()
    tx(s, Inches(0.8), Inches(2.5), Inches(11.7), Inches(0.8), "谢谢 · 欢迎讨论", 36, True, WHITE, PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(3.5), Inches(11.7), Inches(0.5),
       "Q&A · 可展开：StageNet 特征、FACN 训练数据、SH17 serial、SYN 失败个案",
       14, False, RGBColor(0xE2, 0xE8, 0xF0), PP_ALIGN.CENTER)
    tx(s, Inches(0.8), Inches(4.3), Inches(11.7), Inches(0.4),
       "代码入口：python -m greed_coop_mcts  ·  文档：docs/paper/",
       12, False, RGBColor(0x4F, 0xD1, 0xC5), PP_ALIGN.CENTER)


def build():
    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH

    slides = [
        s_cover,
        s_outline,
        s_problem,
        s_rules,
        s_hard,
        s_related,
        s_evolution,
        s_overview,
        s_dual,
        s_meeting_flow,       # 会中详细流程
        s_inter_meeting_flow, # 会间 RRSC 详细流程
        s_ai_role,
        s_stagenet,              # method + same-page ablation
        s_stagenet_ablation_note,  # next-page ablation fine-read
        s_facn,                  # method + same-page ablation
        s_facn_ablation_note,    # next-page FACN vs Serial
        s_protocols,             # toolbox + same-page protocol ablation
        s_ablation,              # importance ranking summary
        s_ai_summary,
        s_baseline,
        s_sh40,
        s_syn10k,
        s_demo,
        s_limit,
        s_takeaways,
        s_qa,
    ]
    n = len(slides)
    for i, fn in enumerate(slides, 1):
        s = news(prs)
        fn(s)
        foot(s, i, n)

    out = OUT / "MioVerse_GroupMeeting_ZH.pptx"
    prs.save(str(out))
    print(f"saved {out} ({n} slides)")
    return out


if __name__ == "__main__":
    build()

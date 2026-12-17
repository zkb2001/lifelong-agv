"""Fill CISC7298 Progress Report 3 using the official Progress Report layout.

Report 3 updates the Meeting-RH / RRSC stack after Report 2: FACN absolute-K,
dense-map serial recovery, modular refactor, and a fresh SH01–40 retest.
Preserves Name / Student ID. Saves next to Progress Report 2.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = ROOT / "CISC7298_Progress_Report_2.docx"
FALLBACK_TEMPLATE = ROOT / "docs" / "CISC7298_Progress_Report_2.docx"
OUT_DOCS = ROOT / "docs" / "CISC7298_Progress_Report_3.docx"
OUT_ROOT = ROOT / "CISC7298_Progress_Report_3.docx"
PRESERVE_NAME = "Zeng Kaibo"
PRESERVE_ID = "MC566823"

SECTION_CONTENTS = {
    "Title and Abstract:": [
        (
            "Title: RRSC / Meeting-RH for Lifelong Warehouse MAPD: "
            "Serial Recovery, FACN-K, and SH01–40 Retest"
        ),
        (
            "Abstract. This Progress Report 3 presents the current lifelong "
            "warehouse MAPD stack—RRSC + Meeting-RH meetings, StageNet, FACN-K, "
            "geometry-gated protocols, and legality-preserving serial recovery—"
            "with difficulty-stratified evidence on SYN 10k (equal easy / mid / "
            "hard quotas). RRSC+FACN-K reaches 100% full100 on easy and medium, "
            "and 3317/3333 on hard (overall 9984/10000; avg_sim 1844.7, "
            "avg_wall 14.4 s). On a seed-0 stratified sample (n=30/tier, "
            "wall=900 s), PIBT/M0/PP/ECBS/Hier collapse on hard (≤3/30 full100) "
            "while RRSC keeps 30/30; ECBS peaks at 17/30 easy and 1/30 hard. "
            "Official SH01–40 remains 40/40 VALID (avg_wall 13.0 s; "
            "≈−6.3 s/map vs historical noFACN)."
        ),
    ],
    "Introduction (with OR w/o Related Work/Literature Review):": [
        (
            "Earlier progress reports established lifelong warehouse MAPD under "
            "FIFO stations and shared validation, and moved from hierarchical "
            "M0–ECBS escalation to a dual-timescale Meeting-RH / RRSC hybrid "
            "with StageNet, FACN, and geometry-gated corridor protocols. This "
            "report evaluates the current shipped stack on its own terms."
        ),
        (
            "Goals of this report. (1) Present the current RRSC + FACN-K + "
            "serial-recovery method. (2) Report reproducible SYN 10k metrics "
            "stratified by easy / medium / hard, including a stratified "
            "PIBT/M0/PP/ECBS/Hier sample (n=30/tier). (3) Report official "
            "SH01–40 and classical SH01–20 baselines, with an honest SH17 "
            "footnote. (4) Restate ablations and list what the final report "
            "will add."
        ),
        (
            "Related work (brief). We still position the stack between windowed "
            "search (RHCR/ECBS) and reactive methods (PIBT): small gated "
            "imitation modules for pose and how-many-busy, plus auditable "
            "geometry-gated rules—not a large end-to-end policy. Serial recovery "
            "is a dense-map contingency, not a completeness claim relative to CBS."
        ),
    ],
    "Methodology:": [
        (
            "Current method. The shipped stack is RRSC (default runtime policy) "
            "with Meeting-RH meetings; FACN’s default checkpoint is absolute-K "
            "facn_k_v1 (legacy Δ-head facn_v2 is fallback only); and when "
            "parallel progress stalls on dense / high-pack maps, a serial "
            "lead-drain mode issues only legal one-step desires through the "
            "same apply/validate path (no teleport). The codebase is modularized "
            "(solve orchestration, mapd_shell, serial_geometry, recovery)."
        ),
        (
            "Dual timescales (recap). Meetings every H=12 ticks (or on stall / "
            "no-progress) select stages and priorities, apply contested-destination "
            "and pad-egress rewrites, then run priority-ordered space-time BFS "
            "inside W∈{16,28} and issue StageContracts (TTL=16). Between meetings, "
            "RRSC ticks follow commits with gap yielding; PGFA helps one focal "
            "agent when mutual yielding stalls progress."
        ),
        (
            "Learning modules. StageNet (MLP 8→64→64; ckpt stage_selector_v1) "
            "scores FINAL / APPROACH / CLEAR and a priority; ASA may fall back "
            "to a teacher from (n, near_pad_deg2). FACN maps 22-D static/dynamic "
            "features to an absolute concurrency class K (preferred) or a legacy "
            "Δ∈{−2,…,+4}; AFA clips harmful updates using geometry. FACN never "
            "chooses which agent is busy—only how many may claim work. RuleNet / "
            "CGPN / Transformer remain off in the default SH evaluation."
        ),
        (
            "Evaluation protocol. Metrics: done / VALID / sim / wall under "
            "PYTHONHASHSEED=0, GREED_SKIP_TRAJ=1, CPU, per-map subprocesses. "
            "Primary stress suite: SYN 10k maps with equal generator quotas "
            "easy / mid / hard (3333 / 3334 / 3333). Classical PIBT/M0/PP/ECBS/"
            "Hier are run on a seed-0 stratified sample of 30 maps per regime "
            "(wall=900 s, sim cap 80k)—a full 10k re-run of ECBS/Hier remains "
            "prohibitive. Official SH01–40 is the course-map retest; SH01–20 "
            "keeps the prior classical contrast. Ablations of StageNet / PGCP / "
            "PGFA use a prior leave-one-out campaign; FACN contrasts use "
            "historical noFACN on SH01–40."
        ),
    ],
    "Experimental Results:": [
        (
            "Settings. Table I lists the current RRSC / Meeting-RH settings used "
            "for the SYN 10k and SH01–40 retests in this report."
        ),
        "__PARAM_TABLE__",
        (
            "Primary comparison by difficulty (Table II). We break SYN maps by "
            "generator regime (easy / medium / hard). RRSC+FACN-K rows use the "
            "full 10k suite; PIBT/M0/PP/ECBS/Hier rows use a seed-0 stratified "
            "sample of 30 maps/tier (wall=900 s). For RRSC, avg_sim / avg_wall "
            "are means over full100∧VALID only. For baselines with incomplete "
            "completion, avg_sim / avg_wall average all maps with a recorded "
            "sim (marked †)—low sim with high wall is usually a timeout, not a "
            "success. RRSC reaches 100% full100 on easy and medium and "
            "3317/3333 on hard (overall 9984/10000; avg_sim 1844.7, "
            "avg_wall 14.4 s). On the matched sample, RRSC is 30/30 full100 in "
            "every tier (easy/mid/hard sim 883 / 1576 / 3211), while ECBS falls "
            "from 17/30 easy to 1/30 hard and Hier from 8–10/30 to 3/30; "
            "PIBT/M0/PP remain near-zero full100 outside a few easy maps."
        ),
        "__TIER_TABLE__",
        (
            "Classical search baselines on official maps (Table II-B, SH01–20). "
            "RRSC+FACN-K keeps 20/20 VALID full completion at avg_wall 15.4 s "
            "versus ECBS 543 s and Hier 1032 s; avg_sim 2404 is inflated by "
            "SH17 (11739 / 80.1 s; ex-SH17 ≈1913 / 12.0 s). PIBT/M0/PP still "
            "fail many maps; their low sim values are not successes."
        ),
        "__RESULTS_TABLE__",
        (
            "SH01–40 retest and FACN contrast (Table III). On official SH maps "
            "the current stack reaches 40/40 VALID full completion with avg_sim "
            "1786 and avg_wall 13.0 s. Versus historical noFACN, average wall "
            "improves by about 6.3 s/map while sim is mixed (20 better / 20 "
            "worse; Δsim dominated by SH17). Leave-one-out ablations: without "
            "StageNet, SH10/SH17 drop to done 60/32; without PGCP, SH10/11/12/17 "
            "lose completion; without PGFA, SH17 can fall to done 20."
        ),
        "__ABLATION_TABLE__",
        (
            "Discussion. The main scaling evidence is the SYN 10k "
            "easy/medium/hard breakdown plus the stratified classical sample: "
            "RRSC stays near-perfect through medium and high on hard, while "
            "windowed ECBS/Hier degrade sharply with regime difficulty and "
            "reactive PIBT/M0/PP rarely finish. SH01–20/40 provide official-map "
            "and noFACN contrasts. Residual risk concentrates on hard SYN maps "
            "and SH17-class serial recovery. The method remains incomplete "
            "relative to CBS, but is a practical Pareto point inside VALID ∧ "
            "high full-completion on both official and synthetic suites."
        ),
    ],
    "Conclusion:": [
        (
            "Progress Report 3 presents the current RRSC / Meeting-RH stack "
            "(StageNet + FACN-K + protocols + serial recovery) with "
            "difficulty-stratified SYN 10k results: easy and medium at 100% "
            "full100; hard at 3317/3333 full100 with overall 9984/10000, "
            "avg_sim 1844.7, avg_wall 14.4 s. A stratified n=30/tier baseline "
            "sample shows ECBS/Hier full100 collapsing on hard while RRSC "
            "keeps 30/30. Official SH01–40 remains 40/40 VALID with wall "
            "≈13.0 s (−6.3 s/map vs noFACN). "
            "Limitations: incomplete vs CBS; hard-regime residuals and SH17 "
            "serial cost; FACN held-out generalization; protocol maintenance; "
            "baselines are a 90-map sample rather than full 10k. "
            "Final report plan: (i) figures; (ii) full ablation appendix; "
            "(iii) threats-to-validity; (iv) unified narrative."
        ),
    ],
}

PARAM_HEADERS = ["Module", "Key settings", "Purpose"]
PARAM_ROWS = [
    [
        "Policy",
        "RRSC default; Meeting-RH H=12; W in {16,28}; TTL=16",
        "Road-rights → stage → greedy ticks + sparse meetings",
    ],
    [
        "Planning",
        "Priority space-time BFS inside W; serial 1-step drain if stalled",
        "Short commits; legality-preserving dense recovery",
    ],
    [
        "StageNet + ASA",
        "MLP 8→64→64; ckpt stage_selector_v1; ASA by (n, near)",
        "Stage pose and priority",
    ],
    [
        "FACN + TBC/AFA",
        "22-D → absolute K (facn_k_v1); AFA geometry clip",
        "How many agents may stay busy",
    ],
    [
        "Protocols",
        "Contested-dest, egress/FG-CEBI/E4, pulse, PGFA, DLO, region admit",
        "Geometry-gated corridor repair",
    ],
    [
        "Evaluation",
        "SYN 10k + n=30/tier baselines; SH01–40/20; seed=0; CPU",
        "Tiered stress + stratified classical + official",
    ],
]

TIER_HEADERS = [
    "Regime",
    "Method",
    "maps",
    "full 100",
    "VALID",
    "avg done",
    "avg sim",
    "avg wall (s)",
]
# Baselines: seed=0 stratified n=30/tier, wall=900 (bench_10k_baselines_tiers).
# † = avg_sim/wall over maps with recorded sim (not full100-only).
# RRSC rows: full SYN 10k; avg_sim/wall over full100∧VALID only.
TIER_ROWS = [
    ["easy", "PIBT", "30", "1/30", "3/30", "88.3", "28358†", "37.6†"],
    ["easy", "M0", "30", "2/30", "30/30", "40.6", "519†", "852†"],
    ["easy", "PP", "30", "0/30", "30/30", "38.1", "474†", "901†"],
    ["easy", "ECBS", "30", "17/30", "22/30", "91.7", "4377†", "557†"],
    ["easy", "Hier", "30", "8/30", "29/30", "66.2", "13751†", "834†"],
    ["easy", "RRSC+FACN-K", "3333", "3333/3333", "3333/3333", "100.0", "847.5", "12.2"],
    ["medium", "PIBT", "30", "0/30", "6/30", "65.2", "56027†", "48.0†"],
    ["medium", "M0", "30", "2/30", "30/30", "27.7", "525†", "850†"],
    ["medium", "PP", "30", "0/30", "30/30", "30.4", "469†", "901†"],
    ["medium", "ECBS", "30", "9/30", "16/30", "79.0", "4119†", "710†"],
    ["medium", "Hier", "30", "10/30", "27/30", "73.3", "4977†", "798†"],
    ["medium", "RRSC+FACN-K", "3334", "3334/3334", "3334/3334", "100.0", "1701.0", "11.7"],
    ["hard", "PIBT", "30", "0/30", "15/30", "19.9", "78160†", "48.7†"],
    ["hard", "M0", "30", "0/30", "29/30", "10.0", "446†", "872†"],
    ["hard", "PP", "30", "0/30", "29/30", "8.7", "371†", "872†"],
    ["hard", "ECBS", "30", "1/30", "15/30", "45.7", "5799†", "790†"],
    ["hard", "Hier", "30", "3/30", "13/30", "61.0", "10277†", "754†"],
    ["hard", "RRSC+FACN-K", "3333", "3317/3333", "3331/3333", "99.8", "2991.1", "19.2"],
    ["ALL", "PIBT", "90", "1/90", "24/90", "57.8", "53637†", "44.8†"],
    ["ALL", "M0", "90", "4/90", "89/90", "26.1", "497†", "858†"],
    ["ALL", "PP", "90", "0/90", "89/90", "25.7", "439†", "892†"],
    ["ALL", "ECBS", "90", "27/90", "53/90", "72.1", "4713†", "686†"],
    ["ALL", "Hier", "90", "21/90", "69/90", "66.8", "9681†", "795†"],
    ["ALL", "RRSC+FACN-K", "10000", "9984/10000", "9998/10000", "99.9", "1844.7", "14.4"],
]

RESULTS_HEADERS = [
    "Method",
    "maps",
    "full 100",
    "VALID",
    "avg done",
    "avg sim",
    "avg wall (s)",
]
RESULTS_ROWS = [
    ["PIBT", "20", "8/20", "20/20", "63.9", "62811", "40.5"],
    ["M0", "20", "4/20", "20/20", "44.6", "942†", "1478.5"],
    ["PP", "20", "1/20", "7/20", "32.4", "848†", "1716.1"],
    ["ECBS", "20", "20/20", "20/20", "100.0", "7364", "542.7"],
    ["Hier", "20", "20/20", "20/20", "100.0", "4018", "1032.1"],
    ["RRSC+FACN-K (ours)*", "20", "20/20", "20/20", "100.0", "2404", "15.4"],
]

ABLATION_HEADERS = ["Setting", "Scope", "Key metric", "Notes"]
ABLATION_ROWS = [
    ["RRSC+FACN-K (ours)", "SH01–40", "40/40; sim 1786; wall 13.0s", "current retest"],
    ["noFACN (historical)", "SH01–40", "sim 1517; wall 19.3s", "wall −6.3s for ours"],
    ["Full vs noFACN sim", "SH01–40", "20 better / 20 worse", "SH17 dominates Δsim"],
    ["no StageNet", "SH10 / SH17", "done 60 / 32", "hard-map pose collapse"],
    ["no PGCP", "SH10/11/12/17", "lose full completion", "corridor tools matter"],
    ["no PGFA", "SH17", "done 20", "mutual-yield failure"],
]


def set_run_font(run, size=11, bold=False, name="Times New Roman"):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    r_fonts.set(qn("w:ascii"), name)
    r_fonts.set(qn("w:hAnsi"), name)
    r_fonts.set(qn("w:eastAsia"), name)


def _clear_cell(cell) -> None:
    cell.text = ""
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_para_in_cell(cell, text: str, *, first=False, bold=False, size=11):
    if first:
        p = cell.paragraphs[0]
    else:
        p = cell.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.first_line_indent = Inches(0.25)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def _add_caption(cell, text: str) -> None:
    p = cell.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Inches(0)
    run = p.add_run(text)
    set_run_font(run, size=10, bold=True)


def _fill_grid(table, headers, rows) -> None:
    for j, h in enumerate(headers):
        c = table.rows[0].cells[j]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        set_run_font(run, size=7, bold=True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows):
        joined = " ".join(str(x).lower() for x in row)
        highlight = (
            "rrsc" in joined
            or "ours" in joined
            or "this report" in joined
            or "facn-k" in joined
        )
        for j, val in enumerate(row):
            c = table.rows[i + 1].cells[j]
            c.text = ""
            run = c.paragraphs[0].add_run(str(val))
            set_run_font(run, size=7, bold=highlight)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER


def _add_param_table_in_cell(cell) -> None:
    _add_caption(cell, "Table I. Key implementation settings (RRSC / Meeting-RH, this report).")
    table = cell.add_table(rows=1 + len(PARAM_ROWS), cols=len(PARAM_HEADERS))
    table.style = "Table Grid"
    _fill_grid(table, PARAM_HEADERS, PARAM_ROWS)
    cell.add_paragraph().paragraph_format.space_after = Pt(6)


def _add_tier_table_in_cell(cell) -> None:
    _add_caption(
        cell,
        "Table II. SYN regimes easy/medium/hard: RRSC = full 10k "
        "(avg_sim/wall over full100∧VALID); PIBT/M0/PP/ECBS/Hier = seed-0 "
        "n=30/tier sample, wall=900 s († = mean over maps with recorded sim).",
    )
    table = cell.add_table(rows=1 + len(TIER_ROWS), cols=len(TIER_HEADERS))
    table.style = "Table Grid"
    _fill_grid(table, TIER_HEADERS, TIER_ROWS)
    cell.add_paragraph().paragraph_format.space_after = Pt(6)


def _add_results_table_in_cell(cell) -> None:
    _add_caption(
        cell,
        "Table II-B. Classical baselines on SH01–20 (not a 10k run). "
        "† incomplete-map sim not comparable. * SH17 = 11739 / 80.1 s; "
        "ex-SH17 ≈ 1913 / 12.0 s.",
    )
    table = cell.add_table(rows=1 + len(RESULTS_ROWS), cols=len(RESULTS_HEADERS))
    table.style = "Table Grid"
    _fill_grid(table, RESULTS_HEADERS, RESULTS_ROWS)
    cell.add_paragraph().paragraph_format.space_after = Pt(6)


def _add_ablation_table_in_cell(cell) -> None:
    _add_caption(
        cell,
        "Table III. SH01–40 retest / FACN contrast and ablation highlights.",
    )
    table = cell.add_table(rows=1 + len(ABLATION_ROWS), cols=len(ABLATION_HEADERS))
    table.style = "Table Grid"
    _fill_grid(table, ABLATION_HEADERS, ABLATION_ROWS)
    cell.add_paragraph().paragraph_format.space_after = Pt(6)


def _set_progress_report_number(doc: Document, n: int = 3) -> None:
    for para in doc.paragraphs:
        texts = [t.text for t in para._element.iter(qn("w:t")) if t.text]
        full = "".join(texts)
        if "Progress Report" in full:
            joined = ""
            for run in para.runs:
                joined += run.text or ""
            if "Progress Report" in joined:
                new = f"Progress Report {n}"
                first = True
                for run in para.runs:
                    if first:
                        run.text = new
                        first = False
                    else:
                        run.text = ""
                if first:
                    run = para.add_run(new)
                    set_run_font(run, size=14, bold=True)
                break


def _ensure_name_id(doc: Document, name: str, student_id: str) -> None:
    for para in doc.paragraphs:
        texts = [t.text for t in para._element.iter(qn("w:t")) if t.text]
        full = "".join(texts).strip()
        if full.startswith("Name:") and name not in full:
            label_done = False
            for run in para.runs:
                if not label_done and "Name" in (run.text or ""):
                    run.text = "Name:"
                    label_done = True
                elif label_done:
                    run.text = ""
            if para.runs:
                para.runs[-1].text = (para.runs[-1].text or "") + f" {name}"
            else:
                run = para.add_run(f"Name: {name}")
                set_run_font(run)
        elif full.startswith("Student ID:") and student_id not in full:
            label_done = False
            for run in para.runs:
                if not label_done and "ID" in (run.text or ""):
                    label_done = True
                elif label_done:
                    run.text = ""
            if para.runs:
                para.runs[-1].text = (para.runs[-1].text or "") + f" {student_id}"
            else:
                run = para.add_run(f"Student ID: {student_id}")
                set_run_font(run)


def _heading_to_table_index(doc: Document) -> dict[str, int]:
    table_i = -1
    mapping: dict[str, int] = {}
    last_heading = None
    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            texts = [t.text for t in child.iter(qn("w:t")) if t.text]
            text = "".join(texts).strip()
            if text.endswith(":") and text in SECTION_CONTENTS:
                last_heading = text
        elif tag == "tbl":
            table_i += 1
            if last_heading is not None and last_heading not in mapping:
                mapping[last_heading] = table_i
                last_heading = None
    return mapping


def fill_template(template: Path) -> Document:
    doc = Document(str(template))
    existing_name, existing_id = PRESERVE_NAME, PRESERVE_ID
    for para in doc.paragraphs:
        texts = [t.text for t in para._element.iter(qn("w:t")) if t.text]
        full = "".join(texts).strip()
        if full.startswith("Name:") and len(full) > 5:
            existing_name = full.split(":", 1)[1].strip() or existing_name
        if full.startswith("Student ID:") and len(full) > 11:
            existing_id = full.split(":", 1)[1].strip() or existing_id

    _set_progress_report_number(doc, 3)

    mapping = _heading_to_table_index(doc)
    if len(mapping) != 5:
        raise RuntimeError(f"Expected 5 section tables, got {mapping}")

    for heading, texts in SECTION_CONTENTS.items():
        ti = mapping[heading]
        cell = doc.tables[ti].cell(0, 0)
        _clear_cell(cell)
        first = True
        for item in texts:
            if item == "__PARAM_TABLE__":
                _add_param_table_in_cell(cell)
                first = False
                continue
            if item == "__TIER_TABLE__":
                _add_tier_table_in_cell(cell)
                first = False
                continue
            if item == "__RESULTS_TABLE__":
                _add_results_table_in_cell(cell)
                first = False
                continue
            if item == "__ABLATION_TABLE__":
                _add_ablation_table_in_cell(cell)
                first = False
                continue
            _add_para_in_cell(cell, item, first=first)
            first = False

    _ensure_name_id(doc, existing_name, existing_id)
    return doc


def _save(doc: Document, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(path))
        return path
    except PermissionError:
        alt = path.with_name(path.stem + "_new" + path.suffix)
        doc.save(str(alt))
        print(f"Permission denied for {path}; wrote {alt}")
        return alt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", type=str, default="")
    ap.add_argument("--also", action="append", default=[])
    args = ap.parse_args()

    if args.template:
        template = Path(args.template)
    elif DEFAULT_TEMPLATE.exists():
        template = DEFAULT_TEMPLATE
    else:
        template = FALLBACK_TEMPLATE
    if not template.exists():
        raise SystemExit(f"Template not found: {template}")

    doc = fill_template(template)
    wrote = _save(doc, OUT_DOCS)
    print(f"Wrote {wrote} ({wrote.stat().st_size} bytes)")
    try:
        shutil.copy2(wrote, OUT_ROOT)
        print(f"Copied {OUT_ROOT}")
    except PermissionError:
        alt = OUT_ROOT.with_name(OUT_ROOT.stem + "_new" + OUT_ROOT.suffix)
        shutil.copy2(wrote, alt)
        print(f"Permission denied for {OUT_ROOT}; copied {alt}")

    for dest_s in args.also:
        dest = Path(dest_s)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wrote, dest)
            print(f"Copied {dest}")
        except PermissionError:
            alt = dest.with_name(dest.stem + "_filled" + dest.suffix)
            shutil.copy2(wrote, alt)
            print(f"Permission denied for {dest}; copied {alt}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate all 8 publication-quality figures (vector PDF + 300-DPI PNG) for TriRAG."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Global Matplotlib style: DejaVu Sans (full Vietnamese diacritics), never fontweight="medium"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelweight": "normal",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

METHOD_ORDER = [
    "bm25", "dense", "hybrid",
    "lightrag", "lightrag_naive", "lightrag_local", "lightrag_global",
    "raptor", "raptor_hybrid", "raptor_traversal",
    "sgrag",
]

METHOD_LABELS = {
    "bm25": "BM25",
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid + Rerank",
    "lightrag": "LightRAG (hybrid)",
    "lightrag_naive": "LightRAG (naive)",
    "lightrag_local": "LightRAG (local)",
    "lightrag_global": "LightRAG (global)",
    "raptor": "RAPTOR (collapsed)",
    "raptor_hybrid": "RAPTOR (hybrid)",
    "raptor_traversal": "RAPTOR (traversal)",
    "sgrag": "SG-RAG",
}

FAMILY_COLORS = {
    "bm25": "#64748B",
    "dense": "#3B82F6",
    "hybrid": "#1D4ED8",
    "lightrag": "#059669",
    "lightrag_naive": "#10B981",
    "lightrag_local": "#34D399",
    "lightrag_global": "#A7F3D0",
    "raptor": "#D97706",
    "raptor_hybrid": "#F59E0B",
    "raptor_traversal": "#FCD34D",
    "sgrag": "#E11D48",
}


def _to_num(val: str):
    s = str(val).strip().strip("*_`%").replace(",", "")
    if s in {"", "–", "--", "None", "nan"}:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return val.strip()


def parse_md_sections(md_path: Path) -> dict[str, pd.DataFrame]:
    text = md_path.read_text(encoding="utf-8")
    sections: dict[str, pd.DataFrame] = {}
    cur_title = "main"
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            cur_title = line[3:].strip()
        elif line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                vals = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if len(vals) == len(headers):
                    rows.append(dict(zip(headers, vals)))
                i += 1
            df = pd.DataFrame(rows)
            for col in df.columns:
                if col not in ("method", "type", "Baseline", "Đủ bằng chứng trong top 5"):
                    df[col] = df[col].map(_to_num)
            sections[cur_title] = df
            cols = set(df.columns)
            if {"method", "context_tokens"}.issubset(cols):
                sections.setdefault("1. Chất lượng truy hồi & sinh câu trả lời", df)
            elif {"method", "index_s"}.issubset(cols):
                sections.setdefault("2. Chi phí lập chỉ mục", df)
            elif {"method", "type"}.issubset(cols):
                sections.setdefault("3. Phân tích theo `type`", df)
            continue
        i += 1
    return sections


def parse_error_table(md_path: Path, heading_prefix: str) -> pd.DataFrame:
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    in_sec = False
    for i, raw in enumerate(lines):
        line = raw.strip()
        if line.startswith("## "):
            in_sec = line.startswith(heading_prefix)
        elif in_sec and line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-:|]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in line.strip("|").split("|")]
            j = i + 2
            rows = []
            while j < len(lines) and lines[j].strip().startswith("|"):
                vals = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                row = {}
                for h, v in zip(headers, vals):
                    if h == "method":
                        row[h] = v
                    else:
                        m = re.match(r"^(\d+)", v.replace(",", ""))
                        row[h] = int(m.group(1)) if m else _to_num(v)
                rows.append(row)
                j += 1
            return pd.DataFrame(rows)
    return pd.DataFrame()


def sort_methods(df: pd.DataFrame) -> pd.DataFrame:
    rank = {m: idx for idx, m in enumerate(METHOD_ORDER)}
    return df.assign(_ord=df["method"].map(lambda m: rank.get(m, 999))).sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


def save_fig(fig: plt.Figure, stem: str, pad_inches: float = 0.14) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    header_color: str,
    fill_color: str = "#FFFFFF",
    edge_color: str = "#CBD5E1",
    title_color: str = "white",
    body_size: float = 8.4,
    title_size: float = 9.4,
) -> None:
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.16",
        facecolor=fill_color, edgecolor=edge_color, linewidth=1.3, zorder=2,
    )
    ax.add_patch(outer)
    hh = min(0.56, h * 0.28)
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=header_color, edgecolor=header_color, linewidth=0.8, zorder=3,
    )
    ax.add_patch(header)
    # Square off bottom corners of header
    rect_patch = mpatches.Rectangle((x, y + h - hh), w, hh * 0.45, facecolor=header_color, edgecolor="none", zorder=3)
    ax.add_patch(rect_patch)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", color=title_color, fontsize=title_size, fontweight="bold", zorder=4)

    body_h = h - hh
    n = len(lines)
    if n > 0:
        top_y = y + body_h - 0.20
        step = (body_h - 0.34) / max(n - 1, 1) if n > 1 else 0
        for idx, line in enumerate(lines):
            ly = (y + body_h / 2) if n == 1 else (top_y - idx * step)
            ax.text(x + 0.16, ly, line, ha="left", va="center", color="#1E293B", fontsize=body_size, fontweight="normal", zorder=4)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#475569", lw: float = 1.6, rad: float = 0.0) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(16.0, 7.0))
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 7.7)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Title banner
    ax.text(8.2, 7.38, "Kiến trúc Hệ thống & Giao thức Đánh giá Thống nhất TriRAG", ha="center", va="center", fontsize=14.0, fontweight="bold", color="#0F172A")
    ax.text(8.2, 6.98, "Pipeline chuẩn hoá: 5 bộ dữ liệu → 11 phương pháp truy hồi (4 họ) → Đóng gói 2.000 tokens → Generator dùng chung → Đánh giá đa tầng", ha="center", va="center", fontsize=9.4, color="#475569")

    # Stage 1: 5 Datasets (widened slightly so all text fits with clean margin)
    _draw_box(
        ax, 0.20, 1.75, 3.05, 4.75,
        "1. 5 Bộ Dữ liệu Đầu vào",
        [
            "• HotpotQA (dev, n=300)",
            "  150 bridge + 150 comp · 2.956 đoạn",
            "• QASPER (n=50, 15 bài báo)",
            "  Tài liệu khoa học dài · 876 đoạn",
            "• UltraDomain (cs.jsonl, n=40)",
            "  Tổng hợp toàn cục · ~150k tok",
            "• FB-ERQA (n=300, 400 .graphml)",
            "  Đồ thị tri thức đa ràng buộc",
            "• Demo tiếng Việt (vi_docs)",
            "  Giáo trình IT4868 + PDF/MD",
        ],
        header_color="#1E293B", fill_color="#F8FAFC", edge_color="#94A3B8", body_size=7.7,
    )

    # Stage 2: Unified Retriever (11 methods / 4 families)
    outer_ret = FancyBboxPatch((3.70, 1.75), 4.05, 4.75, boxstyle="round,pad=0.0,rounding_size=0.18", facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.4, zorder=1)
    ax.add_patch(outer_ret)
    ax.text(5.725, 6.28, "2. Unified Retriever (11 PP / 4 Họ)", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A", zorder=3)
    ax.text(5.725, 5.99, "Giao diện Retriever chuẩn · share_index_from", ha="center", va="center", fontsize=7.9, color="#475569", zorder=3)

    _draw_box(
        ax, 3.87, 4.78, 3.71, 1.00,
        "Baselines & Hybrid Rerank (3 cấu hình)",
        [
            "bm25 (Okapi k1=1.5) · dense (BAAI/bge-m3)",
            "hybrid: RRF [1.0, 1.2] + bge-reranker-v2-m3",
        ],
        header_color="#1D4ED8", fill_color="#EFF6FF", edge_color="#93C5FD", body_size=7.6, title_size=8.4,
    )
    _draw_box(
        ax, 3.87, 3.69, 3.71, 0.96,
        "LightRAG — EMNLP'25 (4 cấu hình)",
        [
            "KG thực thể-quan hệ + vector · 4 chế độ:",
            "lightrag (hybrid), naive, local, global",
        ],
        header_color="#059669", fill_color="#ECFDF5", edge_color="#6EE7B7", body_size=7.6, title_size=8.4,
    )
    _draw_box(
        ax, 3.87, 2.60, 3.71, 0.96,
        "RAPTOR — ICLR'24 (3 cấu hình)",
        [
            "Cây phân cấp UMAP+GMM + tóm tắt LLM:",
            "raptor (collapsed), hybrid, traversal",
        ],
        header_color="#D97706", fill_color="#FFFBEB", edge_color="#FCD34D", body_size=7.6, title_size=8.4,
    )
    _draw_box(
        ax, 3.87, 1.88, 3.71, 0.62,
        "SG-RAG — ACL'26 (0 LLM khi index)",
        [
            "sgrag: KG 3 tầng + khớp đồ thị con sao-cầu",
        ],
        header_color="#E11D48", fill_color="#FFF1F2", edge_color="#FDA4AF", body_size=7.6, title_size=8.4,
    )

    # Stage 3: pack_context
    _draw_box(
        ax, 8.22, 3.82, 2.38, 2.68,
        "3. Đóng gói Ngữ cảnh",
        [
            "pack_context()",
            "Ngân sách: 2.000 tokens",
            "5 loại RetrievedItem:",
            "chunk, summary,",
            "relation, entity, path",
            "chunk_ranked: cắt top-k",
            "vs giữ trọn khối đồ thị",
        ],
        header_color="#4338CA", fill_color="#EEF2FF", edge_color="#A5B4FC", body_size=7.8, title_size=8.9,
    )

    # Stage 4: Shared Generator
    _draw_box(
        ax, 8.22, 1.75, 2.38, 1.76,
        "4. Shared Generator",
        [
            "gemini-3.1-flash-lite",
            "Prompt chuẩn theo tác vụ:",
            "qa_short (64t) · qa_para",
            "qa_long (512t) · vi_cited",
        ],
        header_color="#0F766E", fill_color="#F0FDFA", edge_color="#5EEAD4", body_size=7.8, title_size=8.9,
    )

    # Infrastructure box along bottom (cleanly fitted inside x=0.20..10.60)
    _draw_box(
        ax, 0.20, 0.20, 10.40, 1.12,
        "Hạ tầng Dùng chung: Cache SQLite, Xoay vòng Multi-Key & Resume 2 Pha",
        [
            "• Embedding cache BAAI/bge-m3 (1.024d, L2-norm)  • CachedLLM (SHA-256) + index_llm gemini-3.5-flash-lite  • 15-Key Pool RPM + cooldown 62s",
            "• Quy trình 2 pha (--retrieval-only → run_eval.py resume theo QID) bảo đảm tái lập 100% và không lặp chi phí truy hồi",
        ],
        header_color="#334155", fill_color="#F1F5F9", edge_color="#94A3B8", body_size=7.5, title_size=8.8,
    )

    # Stage 5: Evaluation & Demo
    _draw_box(
        ax, 11.15, 3.60, 5.05, 2.90,
        "5. Đánh giá Đa tầng (eval/)",
        [
            "• Truy hồi mức tài liệu (Doc-level):",
            "  Evidence Recall, All-Evidence, MRR, nDCG@10",
            "• Chất lượng sinh câu trả lời:",
            "  Exact Match (EM), Token F1, Latency p50",
            "• Phân tích lỗi 4 nhóm (F1 < 0.5):",
            "  missing_evid, hop_omission, distractor, gen_err",
            "• Double-Swap LLM-as-a-Judge (UltraDomain):",
            "  gemini-3-flash-preview (Comp, Div, Emp, Overall)",
        ],
        header_color="#7C3AED", fill_color="#F5F3FF", edge_color="#C4B5FD", body_size=7.9, title_size=9.1,
    )

    _draw_box(
        ax, 11.15, 0.20, 5.05, 3.05,
        "6. Demo Tương tác (Streamlit 3 Tab)",
        [
            "• Tab 1 — Hỏi đáp & Trích dẫn nguồn [1], [2]:",
            "  Hiển thị thẻ đáp án chuẩn & huy hiệu bằng chứng",
            "• Tab 2 — So sánh song song 2 phương pháp:",
            "  Đo chênh lệch độ trễ & tỷ lệ trùng nguồn",
            "• Tab 3 — Bảng tổng hợp Benchmark & Lỗi:",
            "  Đọc trực tiếp summary.md & error_analysis.md",
            "• Tự động lập chỉ mục PDF/MD mới (demo_vi)",
            "  Kèm cơ chế hạ tải FP16 / CPU khi GPU <= 4 GB",
        ],
        header_color="#0284C7", fill_color="#F0F9FF", edge_color="#7DD3FC", body_size=7.9, title_size=9.1,
    )

    # Arrows (routed cleanly through open channels, never crossing text)
    _arrow(ax, 3.25, 4.15, 3.70, 4.15)
    _arrow(ax, 7.75, 5.15, 8.22, 5.15)
    _arrow(ax, 9.41, 3.82, 9.41, 3.51)
    _arrow(ax, 10.60, 5.15, 11.15, 5.15)
    _arrow(ax, 10.60, 2.65, 11.15, 4.35)
    # Channel between Box 2/4 (y>=1.75) and Infra (y<=1.32) -> Demo Box 6
    arr_ui = FancyArrowPatch(
        (7.20, 1.75), (11.15, 1.53),
        arrowstyle="-|>,head_length=6,head_width=3.6",
        connectionstyle="angle,angleA=-90,angleB=0,rad=8",
        color="#0284C7", linewidth=1.7, zorder=5,
    )
    ax.add_patch(arr_ui)
    _arrow(ax, 5.725, 1.32, 5.725, 1.75, color="#475569")
    _arrow(ax, 9.41, 1.32, 9.41, 1.75, color="#475569")

    save_fig(fig, "fig1_architecture")


def _draw_slide_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    header_color: str,
    fill_color: str,
    edge_color: str,
    header_h: float = 0.56,
    title_size: float = 12.5,
) -> float:
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.16",
        facecolor=fill_color, edgecolor=edge_color, linewidth=1.6, zorder=2,
    )
    ax.add_patch(outer)
    header = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=header_color, edgecolor=header_color, linewidth=0.8, zorder=3,
    )
    ax.add_patch(header)
    rect_patch = mpatches.Rectangle((x, y + h - header_h), w, header_h * 0.45, facecolor=header_color, edgecolor="none", zorder=3)
    ax.add_patch(rect_patch)
    ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", color="white", fontsize=title_size, fontweight="bold", zorder=4)
    return y + (h - header_h) / 2


def _slide_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#334155", lw: float = 2.6) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=8,head_width=4.6",
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def make_fig1_architecture_slide() -> None:
    fig, ax = plt.subplots(figsize=(16.25, 5.98))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 16.25)
    ax.set_ylim(0, 5.98)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Khối 1: 1. Dữ liệu
    _draw_slide_box(ax, 0.18, 1.10, 2.52, 4.70, "1. Dữ liệu", "#1E293B", "#F8FAFC", "#94A3B8", header_h=0.58, title_size=13.0)
    datasets = ["HotpotQA", "QASPER", "UltraDomain", "FB-ERQA", "Demo Tiếng Việt"]
    ds_top, ds_bot = 4.75, 1.55
    for idx, label in enumerate(datasets):
        ly = ds_top - idx * (ds_top - ds_bot) / (len(datasets) - 1)
        pill = FancyBboxPatch(
            (0.38, ly - 0.25), 2.12, 0.50,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="white", edgecolor="#CBD5E1", linewidth=1.1, zorder=3,
        )
        ax.add_patch(pill)
        ax.text(1.44, ly, label, ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A", zorder=4)

    # Khối 2: 2. Truy hồi (4 Họ · 11 PP)
    _draw_slide_box(ax, 3.20, 1.10, 3.95, 4.70, "2. Truy hồi (4 Họ · 11 PP)", "#1E2761", "#F8FAFC", "#64748B", header_h=0.58, title_size=13.0)
    families = [
        ("Baselines & Hybrid", "BM25 · Dense · Rerank", "#1D4ED8", "#EFF6FF", "#93C5FD"),
        ("LightRAG", "Đồ thị 2 cấp (4 chế độ)", "#059669", "#ECFDF5", "#6EE7B7"),
        ("RAPTOR", "Cây phân cấp (3 chế độ)", "#D97706", "#FFFBEB", "#FCD34D"),
        ("SG-RAG", "Đồ thị con Sao-Cầu", "#E11D48", "#FFF1F2", "#FDA4AF"),
    ]
    fam_h = 0.84
    fam_gap = 0.15
    fam_top = 4.20
    for idx, (ftitle, fsub, fedge, ffill, faccent) in enumerate(families):
        fy = fam_top - idx * (fam_h + fam_gap)
        card = FancyBboxPatch(
            (3.40, fy), 3.55, fam_h,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=ffill, edgecolor=faccent, linewidth=1.6, zorder=3,
        )
        ax.add_patch(card)
        bar = mpatches.Rectangle((3.40, fy), 0.12, fam_h, facecolor=fedge, edgecolor="none", zorder=4)
        ax.add_patch(bar)
        ax.text(3.68, fy + fam_h * 0.65, ftitle, ha="left", va="center", fontsize=12.0, fontweight="bold", color=fedge, zorder=5)
        ax.text(3.68, fy + fam_h * 0.27, fsub, ha="left", va="center", fontsize=10.8, fontweight="normal", color="#1E293B", zorder=5)

    # Khối 3: 3. Đóng gói
    cy3 = _draw_slide_box(ax, 7.65, 1.10, 2.45, 4.70, "3. Đóng gói", "#4338CA", "#EEF2FF", "#818CF8", header_h=0.58, title_size=13.0)
    ax.text(8.875, cy3 + 0.72, "pack_context()", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#312E81", zorder=4)
    ax.text(8.875, cy3, "Trần 2.000 tokens", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(8.875, cy3 - 0.72, "Chuẩn hoá ngữ cảnh", ha="center", va="center", fontsize=11.8, fontweight="normal", color="#334155", zorder=4)

    # Khối 4: 4. Sinh Đáp án
    cy4 = _draw_slide_box(ax, 10.60, 1.10, 2.45, 4.70, "4. Sinh Đáp án", "#0F766E", "#F0FDFA", "#5EEAD4", header_h=0.58, title_size=13.0)
    ax.text(11.825, cy4 + 0.72, "Shared LLM", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#115E59", zorder=4)
    ax.text(11.825, cy4, "Gemini Flash-Lite", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#1E293B", zorder=4)
    ax.text(11.825, cy4 - 0.72, "Prompt theo tác vụ", ha="center", va="center", fontsize=11.8, fontweight="normal", color="#334155", zorder=4)

    # Khối 5: 5. Đánh giá (trên phải)
    cy5 = _draw_slide_box(ax, 13.55, 3.58, 2.52, 2.22, "5. Đánh giá", "#7C3AED", "#F5F3FF", "#C4B5FD", header_h=0.54, title_size=12.8)
    ax.text(14.81, cy5 + 0.30, "EM · F1 · Recall", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#4C1D95", zorder=4)
    ax.text(14.81, cy5 - 0.30, "LLM Judge & Lỗi", ha="center", va="center", fontsize=11.8, fontweight="normal", color="#1E293B", zorder=4)

    # Khối 6: 6. Demo Web (dưới phải)
    cy6 = _draw_slide_box(ax, 13.55, 1.10, 2.52, 2.22, "6. Demo Web", "#0284C7", "#F0F9FF", "#7DD3FC", header_h=0.54, title_size=12.8)
    ax.text(14.81, cy6 + 0.30, "Streamlit 3 Tab", ha="center", va="center", fontsize=12.2, fontweight="bold", color="#075985", zorder=4)
    ax.text(14.81, cy6 - 0.30, "Trích dẫn & So sánh", ha="center", va="center", fontsize=11.8, fontweight="normal", color="#1E293B", zorder=4)

    # Thanh nền tảng dưới cùng
    infra = FancyBboxPatch(
        (0.18, 0.16), 15.89, 0.72,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#334155", edgecolor="#1E293B", linewidth=1.2, zorder=2,
    )
    ax.add_patch(infra)
    ax.text(
        8.125, 0.52,
        "Hạ tầng chung:   BAAI/bge-m3   ·   Cache SQLite   ·   15-Key Pool   ·   Resume 2 Pha",
        ha="center", va="center", fontsize=12.2, fontweight="bold", color="#FFFFFF", zorder=3,
    )

    # Mũi tên chính theo luồng ngang
    _slide_arrow(ax, 2.70, 3.45, 3.20, 3.45)
    _slide_arrow(ax, 7.15, 3.45, 7.65, 3.45)
    _slide_arrow(ax, 10.10, 3.45, 10.60, 3.45)
    # Hai mũi tên tách nhánh sang 5 & 6
    _slide_arrow(ax, 13.05, 4.15, 13.55, 4.69, color="#7C3AED")
    _slide_arrow(ax, 13.05, 2.75, 13.55, 2.21, color="#0284C7")
    # Mũi tên ngắn từ thanh hạ tầng lên Khối 2, Khối 4 và Khối 6
    _slide_arrow(ax, 5.175, 0.88, 5.175, 1.10, color="#475569", lw=2.2)
    _slide_arrow(ax, 11.825, 0.88, 11.825, 1.10, color="#475569", lw=2.2)
    _slide_arrow(ax, 14.81, 0.88, 14.81, 1.10, color="#475569", lw=2.2)

    save_fig(fig, "fig1_architecture_slide", pad_inches=0.06)


def make_fig2_hotpot_main(hp_main: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    df_r = hp_main.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df_r))
    h = 0.21
    metrics_r = [
        ("evidence_recall", "Evidence Recall (%)", "#1D4ED8"),
        ("evidence_all", "All-Evidence Recall (%)", "#059669"),
        ("mrr", "MRR (%)", "#D97706"),
        ("ndcg@10", "nDCG@10 (%)", "#7C3AED"),
    ]
    for idx, (col, label, color) in enumerate(metrics_r):
        offset = (1.5 - idx) * h
        vals = df_r[col].values
        bars = ax1.barh(y + offset, vals, height=h, label=label, color=color, alpha=0.92)
        for b, v in zip(bars, vals):
            if idx in (0, 1):
                ax1.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.6, color="#0F172A", fontweight="bold" if v >= 90 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_r["method"]], fontweight="normal")
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("Điểm (%)")
    ax1.set_title("A. Chất lượng Truy hồi (HotpotQA, 11 phương pháp)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.8)

    df_g = hp_main.dropna(subset=["em", "f1"]).iloc[::-1].reset_index(drop=True)
    yg = np.arange(len(df_g))
    hg = 0.35
    b_em = ax2.barh(yg + hg / 2, df_g["em"], height=hg, label="Exact Match (EM %)", color="#3B82F6", alpha=0.92)
    b_f1 = ax2.barh(yg - hg / 2, df_g["f1"], height=hg, label="Token F1 (%)", color="#E11D48", alpha=0.92)
    for bars in (b_em, b_f1):
        for b in bars:
            v = b.get_width()
            ax2.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.0, color="#0F172A", fontweight="bold" if v >= 68 else "normal")

    ax2.set_yticks(yg)
    ax2.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_g["method"]], fontweight="normal")
    ax2.set_xlim(0, 84)
    ax2.set_xlabel("Điểm (%)")
    ax2.set_title("B. Chất lượng Sinh câu trả lời End-to-End")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=9.0)

    fig.suptitle("HotpotQA (n = 300): Đánh giá tổng thể Truy hồi & Sinh câu trả lời trên 11 phương pháp", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig2_hotpot_main")


def make_fig3_hotpot_bridge_comp(hp_type: pd.DataFrame) -> None:
    piv_all = hp_type.pivot(index="method", columns="type", values="evidence_all").reindex(METHOD_ORDER)
    piv_f1 = hp_type.pivot(index="method", columns="type", values="f1").reindex(METHOD_ORDER)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True)
    y = np.arange(len(METHOD_ORDER))[::-1]
    h = 0.36

    for ax, piv, title, xlim in [
        (ax1, piv_all, "A. All-Evidence Recall (%): Bridge vs Comparison", 114),
        (ax2, piv_f1, "B. Token F1 (%): Bridge vs Comparison", 93),
    ]:
        b1 = ax.barh(y + h / 2, piv["bridge"].values, height=h, label="Bridge (150 câu — suy luận bắc cầu)", color="#1D4ED8", alpha=0.92)
        b2 = ax.barh(y - h / 2, piv["comparison"].values, height=h, label="Comparison (150 câu — so sánh 2 thực thể)", color="#D97706", alpha=0.92)
        for bars in (b1, b2):
            for b in bars:
                v = b.get_width()
                ax.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.2, color="#0F172A")
        ax.set_xlim(0, xlim)
        ax.set_xlabel("Điểm (%)")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=8.8)

    ax1.set_yticks(y)
    ax1.set_yticklabels([METHOD_LABELS.get(m, m) for m in METHOD_ORDER], fontweight="normal")
    fig.suptitle("HotpotQA (n = 300): Phân tách suy luận Bridge (150) vs Comparison (150)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig3_hotpot_bridge_comp")


def make_fig4_hotpot_tradeoff(hp_main: pd.DataFrame, hp_cost: pd.DataFrame) -> None:
    hp_merged = hp_main.merge(hp_cost, on="method").copy()
    hp_merged["total_s_p50"] = (hp_merged["retrieval_ms_p50"] + hp_merged["generation_ms_p50"]) / 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5))
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]

    # Panel A: Retrieval p50 (log ms) vs All-Evidence Recall
    for _, r in hp_merged.iterrows():
        m = r["method"]
        c = FAMILY_COLORS.get(m, "#64748B")
        sz = max(85, (r["context_tokens"] / 2000.0) * 330)
        ax1.scatter(r["retrieval_ms_p50"], r["evidence_all"], s=sz, color=c, alpha=0.90, edgecolors="#0F172A", linewidth=1.0, zorder=3)

    label_pos = {
        "raptor": (0.85, 99.0, "left"),
        "lightrag_naive": (15.0, 96.5, "center"),
        "sgrag": (150.0, 99.0, "center"),
        "hybrid": (3500.0, 99.5, "center"),
        "raptor_hybrid": (28.0, 72.0, "left"),
        "dense": (460.0, 69.5, "center"),
        "lightrag": (3400.0, 72.0, "center"),
        "lightrag_local": (48.0, 57.5, "left"),
        "bm25": (15.0, 44.0, "left"),
        "lightrag_global": (460.0, 34.0, "left"),
        "raptor_traversal": (4.5, 22.5, "left"),
    }
    for _, r in hp_merged.iterrows():
        m = r["method"]
        tx, ty, ha = label_pos[m]
        ax1.annotate(
            f"{METHOD_LABELS.get(m, m)}\n({r['retrieval_ms_p50']:.1f}ms, {r['evidence_all']:.1f}%)",
            (r["retrieval_ms_p50"], r["evidence_all"]),
            xytext=(tx, ty), textcoords="data", ha=ha, va="center", fontsize=7.9, color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.85, shrinkA=0, shrinkB=5),
            zorder=4,
        )
    ax1.set_xscale("log")
    ax1.set_xlim(0.7, 26000)
    ax1.set_ylim(14, 110)
    ax1.set_xlabel("Độ trễ truy hồi p50 (ms, thang log)")
    ax1.set_ylabel("All-Evidence Recall (%)")
    ax1.set_title("A. Độ trễ Retrieval p50 vs All-Evidence Recall\n(kích thước bóng tỷ lệ với context_tokens)")

    # Panel B: Stacked End-to-End latency p50 + Token F1
    df_lat = hp_merged.sort_values("f1", ascending=True).reset_index(drop=True)
    y_lat = np.arange(len(df_lat))
    ret_s = df_lat["retrieval_ms_p50"] / 1000.0
    gen_s = df_lat["generation_ms_p50"] / 1000.0
    ax2.barh(y_lat, ret_s, height=0.58, label="Retrieval p50 (s)", color="#3B82F6", alpha=0.92)
    ax2.barh(y_lat, gen_s, left=ret_s, height=0.58, label="Generation p50 (s)", color="#F59E0B", alpha=0.92)
    for idx, (_, r) in enumerate(df_lat.iterrows()):
        tot = r["total_s_p50"]
        ax2.text(tot + 0.08, idx, f"{tot:.2f}s  |  F1 = {r['f1']:.1f}%", va="center", fontsize=8.3, color="#0F172A", fontweight="bold")
    ax2.set_yticks(y_lat)
    ax2.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_lat["method"]], fontsize=9.2)
    ax2.set_xlim(0, 8.7)
    ax2.set_xlabel("Tổng độ trễ End-to-End p50 (giây)")
    ax2.set_title("B. Độ trễ End-to-End (Retrieval + Generation) & Token F1\n(sắp xếp tăng dần theo Token F1)")
    ax2.legend(loc="lower right", fontsize=8.8)

    # Panel C: Index Time & Index MB
    df_c = hp_merged.iloc[::-1].reset_index(drop=True)
    y_c = np.arange(len(df_c))
    bars_t = ax3.barh(y_c, df_c["index_s"], height=0.58, color=[FAMILY_COLORS.get(m, "#64748B") for m in df_c["method"]], alpha=0.92)
    for b, (_, r) in zip(bars_t, df_c.iterrows()):
        ax3.text(b.get_width() + 55, b.get_y() + b.get_height() / 2, f"{r['index_s']:,.1f}s | {r['index_mb']:.1f} MB", va="center", fontsize=8.3, color="#0F172A")
    ax3.set_yticks(y_c)
    ax3.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_c["method"]], fontsize=9.2)
    ax3.set_xlim(0, 5650)
    ax3.set_xlabel("Thời gian lập chỉ mục (giây)")
    ax3.set_title("C. Thời gian & Dung lượng chỉ mục trên đĩa (index_s & index_mb)")

    # Panel D: Index LLM tokens & calls
    df_llm = hp_merged[hp_merged["index_llm_calls"] > 0].copy()
    x = np.arange(len(df_llm))
    w = 0.34
    b_in = ax4.bar(x - w / 2, df_llm["index_llm_in_tok"] / 1000.0, width=w, label="Input (nghìn tokens)", color="#1D4ED8", alpha=0.92)
    b_out = ax4.bar(x + w / 2, df_llm["index_llm_out_tok"] / 1000.0, width=w, label="Output (nghìn tokens)", color="#D97706", alpha=0.92)
    for b in list(b_in) + list(b_out):
        ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 10, f"{b.get_height():.1f}k", ha="center", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax4.set_xticks(x)
    ax4.set_xticklabels([f"{METHOD_LABELS.get(m, m)}\n({int(c)} LLM calls)" for m, c in zip(df_llm["method"], df_llm["index_llm_calls"])], fontsize=9.6)
    ax4.set_ylim(0, 565)
    ax4.set_ylabel("Số token LLM lúc index (nghìn tokens)")
    ax4.set_title("D. Chi phí LLM lúc lập chỉ mục (index_llm_in/out_tok)\n(9 phương pháp còn lại = 0 lượt LLM)")
    ax4.legend(loc="upper left", fontsize=9.0)

    fig.suptitle("HotpotQA (n = 300): Dashboard đánh đổi Chất lượng – Độ trễ Online – Chi phí lập chỉ mục", fontsize=14.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig4_hotpot_tradeoff")


def make_fig5_hotpot_errors(hp_err_gen: pd.DataFrame, hp_err_lr: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5), gridspec_kw={"width_ratios": [1.22, 1.0]})

    err_cols_gen = [
        ("missing_evidence", "Thiếu ngữ cảnh rỗng (0 câu ở mọi PP)", "#94A3B8"),
        ("constraint_or_hop_omission", "Thiếu hop / điều kiện (0 < EvidRec < 1)", "#F59E0B"),
        ("wrong_distractor", "Truy hồi nhầm nhiễu (EvidRec = 0)", "#E11D48"),
        ("generation_or_hallucination", "Đủ bằng chứng nhưng LLM trả lời sai", "#1D4ED8"),
    ]

    df_eg = hp_err_gen.iloc[::-1].reset_index(drop=True)
    y1 = np.arange(len(df_eg))
    left = np.zeros(len(df_eg))
    for col, label, color in err_cols_gen:
        vals = df_eg[col].values
        ax1.barh(y1, vals, left=left, height=0.58, label=label, color=color, alpha=0.92)
        for idx, v in enumerate(vals):
            if v >= 14:
                ax1.text(left[idx] + v / 2, y1[idx], f"{int(v)}", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        left += vals
    for idx, tot in enumerate(df_eg["n_wrong"]):
        ax1.text(tot + 3, y1[idx], f"{int(tot)}/300 ({tot/3:.1f}%)", va="center", fontsize=8.5, color="#0F172A")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_eg["method"]], fontweight="normal")
    ax1.set_xlim(0, 305)
    ax1.set_xlabel("Số câu trả lời sai (F1 < 0.5)")
    ax1.set_title("A. Phân bố lỗi 4 nhóm End-to-End (11 phương pháp)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8.0)

    df_el = hp_err_lr.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(df_el))
    left2 = np.zeros(len(df_el))
    for col, label, color in err_cols_gen[1:3]:
        vals = df_el[col].values
        ax2.barh(y2, vals, left=left2, height=0.50, label=label, color=color, alpha=0.92)
        for idx, v in enumerate(vals):
            if v >= 10:
                ax2.text(left2[idx] + v / 2, y2[idx], f"{int(v)}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        left2 += vals
    for idx, tot in enumerate(df_el["n_incomplete"]):
        ax2.text(tot + 3, y2[idx], f"{int(tot)}/300 ({tot/3:.1f}%)", va="center", fontsize=8.7, color="#0F172A")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_el["method"]], fontweight="normal")
    ax2.set_xlim(0, 248)
    ax2.set_xlabel("Số câu thiếu bằng chứng (evidence_all < 1)")
    ax2.set_title("B. Lỗi thiếu bằng chứng truy hồi của LightRAG (4 biến thể)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8.3)

    fig.suptitle("HotpotQA (n = 300): Phân tích phân bố lỗi End-to-End & Truy hồi LightRAG", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig5_hotpot_errors")


def make_fig6_qasper_raptor(qasper_main: pd.DataFrame, qasper_err: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.28, 1.0]})

    df_q = qasper_main.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df_q))
    h = 0.21
    q_metrics = [
        ("evidence_recall", "Evidence Recall (%)", "#1D4ED8"),
        ("evidence_all", "All-Evidence Recall (%)", "#059669"),
        ("mrr", "MRR (%)", "#D97706"),
        ("f1", "Token F1 (%)", "#E11D48"),
    ]
    for idx, (col, label, color) in enumerate(q_metrics):
        offset = (1.5 - idx) * h
        vals = df_q[col].values
        bars = ax1.barh(y + offset, vals, height=h, label=label, color=color, alpha=0.92)
        for b, v in zip(bars, vals):
            if idx in (0, 3):
                ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=8.0, color="#0F172A", fontweight="bold" if (idx == 0 and v >= 58) else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_q["method"]], fontweight="normal")
    ax1.set_xlim(0, 72)
    ax1.set_xlabel("Điểm (%)")
    ax1.set_title("A. Chất lượng Truy hồi & Token F1 trên QASPER (n = 50)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5)

    err_cols_gen = [
        ("constraint_or_hop_omission", "Thiếu hop / đoạn (0 < EvidRec < 1)", "#F59E0B"),
        ("wrong_distractor", "Truy hồi nhầm nhiễu (EvidRec = 0)", "#E11D48"),
        ("generation_or_hallucination", "Đủ bằng chứng nhưng sinh sai / diễn giải", "#1D4ED8"),
    ]
    df_qe = qasper_err.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(df_qe))
    left = np.zeros(len(df_qe))
    for col, label, color in err_cols_gen:
        vals = df_qe[col].values
        ax2.barh(y2, vals, left=left, height=0.55, label=label, color=color, alpha=0.92)
        for idx, v in enumerate(vals):
            if v >= 5:
                ax2.text(left[idx] + v / 2, y2[idx], f"{int(v)}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        left += vals
    for idx, tot in enumerate(df_qe["n_wrong"]):
        ax2.text(tot + 0.6, y2[idx], f"{int(tot)}/50", va="center", fontsize=8.8, color="#0F172A")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([METHOD_LABELS.get(m, m) for m in df_qe["method"]], fontweight="normal")
    ax2.set_xlim(0, 50)
    ax2.set_xlabel("Số câu có F1 < 0.5")
    ax2.set_title("B. Cơ cấu 3 nhóm lỗi thực tế trên QASPER (n = 50)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, fontsize=8.3)

    fig.suptitle("Thực nghiệm (B1) — QASPER (n = 50): Cây phân cấp RAPTOR trên tài liệu khoa học dài", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig6_qasper_raptor")


def make_fig7_ultradomain_judge(ud_main: pd.DataFrame, ud_judge_dense: dict, ud_judge_naive: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.5), gridspec_kw={"width_ratios": [1.1, 1.1, 1.0]})

    criteria = ["Comprehensiveness", "Diversity", "Empowerment", "Overall"]
    y = np.arange(len(criteria))[::-1]

    def plot_judge(ax, summary_obj, label_a, label_b, color_a, color_b, txt_b_color, title):
        wr = summary_obj["win_rates"]
        a_pct = np.array([wr[c]["A"] * 100 for c in criteria])
        b_pct = np.array([wr[c]["B"] * 100 for c in criteria])
        n_votes = [int(wr[c]["n_votes"]) for c in criteria]
        ax.barh(y, a_pct, height=0.52, color=color_a, label=label_a)
        ax.barh(y, b_pct, left=a_pct, height=0.52, color=color_b, label=label_b)
        ax.axvline(50, color="#0F172A", linestyle="--", linewidth=1.1, alpha=0.80)
        for yi, ap, bp, nv in zip(y, a_pct, b_pct, n_votes):
            ax.text(ap / 2, yi, f"{ap:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
            ax.text(ap + bp / 2, yi, f"{bp:.1f}%", ha="center", va="center", color=txt_b_color, fontweight="bold", fontsize=9.0)
            ax.text(101.5, yi, f"n={nv}", va="center", fontsize=8.4, color="#475569")
        ax.set_yticks(y)
        ax.set_yticklabels(criteria, fontweight="normal")
        ax.set_xlim(0, 115)
        ax.set_xlabel("Tỷ lệ thắng (%) — loại phiếu Tie")
        ax.set_title(title)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.6)

    plot_judge(ax1, ud_judge_dense, "LightRAG (hybrid)", "Dense (bge-m3)", "#059669", "#3B82F6", "white", "A. Win-rate: LightRAG vs Dense")
    plot_judge(ax2, ud_judge_naive, "LightRAG (hybrid)", "LightRAG (naive)", "#059669", "#34D399", "#0F172A", "B. Win-rate: LightRAG vs Naive")

    xu = np.arange(len(ud_main))
    wu = 0.36
    br = ax3.bar(xu - wu / 2, ud_main["retrieval_ms_p50"], width=wu, label="Retrieval p50 (ms)", color="#3B82F6")
    bg = ax3.bar(xu + wu / 2, ud_main["generation_ms_p50"], width=wu, label="Generation p50 (ms)", color="#D97706")
    for b in list(br) + list(bg):
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 120, f"{b.get_height():,.0f}", ha="center", fontsize=8.2, color="#0F172A")
    ax3.set_xticks(xu)
    ax3.set_xticklabels([METHOD_LABELS.get(m, m) for m in ud_main["method"]], rotation=10)
    ax3.set_ylim(0, 6350)
    ax3.set_ylabel("Độ trễ trung vị (ms)")
    ax3.set_title("C. Độ trễ Retrieval & Generation p50")
    ax3.legend(loc="upper right", fontsize=8.6)

    fig.suptitle("Thực nghiệm (B2) — UltraDomain (n = 40): Double-Swap LLM-as-a-Judge & Độ trễ", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "fig7_ultradomain_judge")


def make_fig8_erqa_cross(hp_main: pd.DataFrame, qasper_main: pd.DataFrame, erqa_main: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    erqa_cols = ["evidence_recall", "evidence_all", "recall@5", "mrr", "ndcg@10", "em", "f1"]
    erqa_labels = ["EvidRecall", "EvidAll", "Recall@5", "MRR", "nDCG@10", "EM", "F1"]
    x = np.arange(len(erqa_cols))
    w = 0.36
    er_bm25 = erqa_main.set_index("method").loc["bm25", erqa_cols].fillna(0).values
    er_sgrag = erqa_main.set_index("method").loc["sgrag", erqa_cols].values

    b1 = ax1.bar(x - w / 2, er_bm25, width=w, label="BM25 (retrieval-only)", color="#64748B", alpha=0.92)
    b2 = ax1.bar(x + w / 2, er_sgrag, width=w, label="SG-RAG (full, 0 LLM index)", color="#E11D48", alpha=0.92)
    for i, b in enumerate(b1):
        val = er_bm25[i]
        txt = f"{val:.1f}" if erqa_cols[i] not in ("em", "f1") else "N/A"
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.3, txt, ha="center", fontsize=8.0, color="#334155")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.3, f"{b.get_height():.1f}", ha="center", fontsize=8.2, color="#881337", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(erqa_labels, rotation=14)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Điểm (%)")
    ax1.set_title("A. Thực nghiệm (B3) — FB-ERQA (n = 300): BM25 vs SG-RAG")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.8)

    cross_rows = [
        ("HotpotQA (n=300)", {
            "BM25": hp_main.set_index("method").loc["bm25", "evidence_recall"],
            "Hybrid+Rerank": hp_main.set_index("method").loc["hybrid", "evidence_recall"],
            "RAPTOR": hp_main.set_index("method").loc["raptor", "evidence_recall"],
            "LightRAG": hp_main.set_index("method").loc["lightrag", "evidence_recall"],
            "SG-RAG": hp_main.set_index("method").loc["sgrag", "evidence_recall"],
        }),
        ("QASPER (n=50)", {
            "BM25": qasper_main.set_index("method").loc["bm25", "evidence_recall"],
            "Hybrid+Rerank": qasper_main.set_index("method").loc["hybrid", "evidence_recall"],
            "RAPTOR": qasper_main.set_index("method").loc["raptor_traversal", "evidence_recall"],
        }),
        ("FB-ERQA (n=300)", {
            "BM25": erqa_main.set_index("method").loc["bm25", "evidence_recall"],
            "SG-RAG": erqa_main.set_index("method").loc["sgrag", "evidence_recall"],
        }),
    ]
    rep_methods = ["BM25", "Hybrid+Rerank", "RAPTOR", "LightRAG", "SG-RAG"]
    rep_colors = {
        "BM25": "#64748B",
        "Hybrid+Rerank": "#1D4ED8",
        "RAPTOR": "#D97706",
        "LightRAG": "#059669",
        "SG-RAG": "#E11D48",
    }
    xd = np.arange(len(cross_rows))
    wd = 0.155
    for g_idx, (_, data_map) in enumerate(cross_rows):
        avail = [m for m in rep_methods if m in data_map]
        m_count = len(avail)
        for k_idx, rm in enumerate(avail):
            px = xd[g_idx] + (k_idx - (m_count - 1) / 2.0) * wd
            v = data_map[rm]
            ax2.bar(px, v, width=wd, color=rep_colors[rm], alpha=0.93)
            ax2.text(px, v + 1.3, f"{v:.1f}", ha="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    handles = [plt.Rectangle((0, 0), 1, 1, color=rep_colors[rm]) for rm in rep_methods]
    ax2.set_xticks(xd)
    ax2.set_xticklabels([name for name, _ in cross_rows], fontweight="normal")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Evidence Recall (%)")
    ax2.set_title("B. Đối chiếu Evidence Recall liên bộ dữ liệu (đại diện mỗi họ)")
    ax2.legend(handles, rep_methods, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)

    fig.suptitle("Thực nghiệm (B3) — FB-ERQA & Đối chiếu Evidence Recall giữa 3 bộ dữ liệu", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_fig(fig, "fig8_erqa_cross")


def main() -> None:
    hp_sec = parse_md_sections(RESULTS_DIR / "hotpot_common" / "summary.md")
    hp_main = sort_methods(hp_sec["1. Chất lượng truy hồi & sinh câu trả lời"])
    hp_cost = sort_methods(hp_sec["2. Chi phí lập chỉ mục"])
    hp_type = hp_sec["3. Phân tích theo `type`"]
    hp_err_gen = sort_methods(parse_error_table(RESULTS_DIR / "hotpot_common" / "error_analysis.md", "## Phân bố các loại lỗi"))
    hp_err_lr = sort_methods(parse_error_table(RESULTS_DIR / "hotpot_common" / "error_analysis.md", "## Phân tích lỗi truy hồi"))

    qasper_sec = parse_md_sections(RESULTS_DIR / "repro_raptor_qasper" / "summary.md")
    qasper_main = sort_methods(qasper_sec["1. Chất lượng truy hồi & sinh câu trả lời"])
    qasper_err = sort_methods(parse_error_table(RESULTS_DIR / "repro_raptor_qasper" / "error_analysis.md", "## Phân bố các loại lỗi"))

    erqa_sec = parse_md_sections(RESULTS_DIR / "repro_sgrag_erqa" / "summary.md")
    erqa_main = sort_methods(erqa_sec["1. Chất lượng truy hồi & sinh câu trả lời"])

    ud_sec = parse_md_sections(RESULTS_DIR / "repro_lightrag_ud" / "summary.md")
    ud_main = sort_methods(ud_sec["1. Chất lượng truy hồi & sinh câu trả lời"])
    ud_judge_dense = json.loads((RESULTS_DIR / "repro_lightrag_ud" / "judge_lightrag_vs_dense.json").read_text(encoding="utf-8"))["summary"]
    ud_judge_naive = json.loads((RESULTS_DIR / "repro_lightrag_ud" / "judge_lightrag_vs_lightrag_naive.json").read_text(encoding="utf-8"))["summary"]

    make_fig1_architecture()
    make_fig1_architecture_slide()
    make_fig2_hotpot_main(hp_main)
    make_fig3_hotpot_bridge_comp(hp_type)
    make_fig4_hotpot_tradeoff(hp_main, hp_cost)
    make_fig5_hotpot_errors(hp_err_gen, hp_err_lr)
    make_fig6_qasper_raptor(qasper_main, qasper_err)
    make_fig7_ultradomain_judge(ud_main, ud_judge_dense, ud_judge_naive)
    make_fig8_erqa_cross(hp_main, qasper_main, erqa_main)


if __name__ == "__main__":
    main()

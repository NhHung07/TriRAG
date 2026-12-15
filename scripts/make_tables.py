#!/usr/bin/env python3
"""Xuất bảng tổng hợp kết quả (Markdown + LaTeX) cho báo cáo."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from trirag.config import resolve_cli_config
from trirag.eval.summary import MAIN_COLS, _is_pct, summary_tables, to_markdown
from trirag.utils import read_json

JUDGE_CRITERIA = ("Comprehensiveness", "Diversity", "Empowerment", "Overall")
JUDGE_COLS = ["Cặp so sánh (A vs B)", "Tiêu chí", "A win (%)", "B win (%)", "Số phiếu hợp lệ (n_votes)"]


def load_judge_rows(out_dir: Path, bold_overall: bool = True) -> list[dict]:
    """Đọc các file ``judge_*.json`` trong ``out_dir`` thành danh sách hàng tóm tắt Win-rate."""
    rows: list[dict] = []
    for jpath in sorted(out_dir.glob("judge_*.json")):
        data = read_json(jpath)
        summary = data.get("summary") or {}
        ma = summary.get("method_a", "")
        mb = summary.get("method_b", "")
        wr = summary.get("win_rates") or {}
        if not ma or not mb or not wr:
            continue
        pair_label = f"`{ma}` vs `{mb}`" if bold_overall else f"{ma} vs {mb}"
        for crit in JUDGE_CRITERIA:
            if crit not in wr:
                continue
            item = wr[crit]
            crit_label = f"**{crit}**" if (bold_overall and crit == "Overall") else crit
            a_val = float(item["A"]) * 100.0
            b_val = float(item["B"]) * 100.0
            n_votes = int(item["n_votes"])
            rows.append({
                "Cặp so sánh (A vs B)": pair_label,
                "Tiêu chí": crit_label,
                "A win (%)": f"**{a_val:.1f}**" if (bold_overall and crit == "Overall") else a_val,
                "B win (%)": f"**{b_val:.1f}**" if (bold_overall and crit == "Overall") else b_val,
                "Số phiếu hợp lệ (n_votes)": f"**{n_votes}**" if (bold_overall and crit == "Overall") else n_votes,
            })
    return rows


def to_latex(rows: list[dict], cols: list[str]) -> str:
    """Chuyển bảng tổng hợp thành mã LaTeX ``tabular`` (dùng gói ``booktabs``)."""
    if not rows:
        return ""
    cols = [c for c in cols if any(c in r for r in rows)]

    def fmt(c: str, v) -> str:
        """Định dạng từng giá trị sang chuỗi LaTeX, thoát dấu gạch dưới và quy đổi phần trăm."""
        if isinstance(v, float):
            if math.isnan(v):
                return "--"
            return f"{v * 100:.1f}" if _is_pct(c) else f"{v:,.1f}"
        return str(v).replace("_", "\\_")

    header = " & ".join(c.replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\"
    body = [" & ".join(fmt(c, r.get(c, "")) for c in cols) + " \\\\" for r in rows]
    spec = "l" + "r" * (len(cols) - 1)
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header, "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]) + "\n"


def main() -> None:
    """Điểm vào CLI: tạo bảng ``summary.md`` và ``summary.tex`` trong thư mục kết quả thí nghiệm."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="", help="Đường dẫn tới file YAML cấu hình")
    ap.add_argument("--exp", default="", help="Tên experiment (nếu không truyền --config)")
    ap.add_argument("--group-by", default="type", help="Trường trong meta để phân tách (VD: type = bridge/comparison)")
    args = ap.parse_args()

    if not args.config and not args.exp:
        ap.error("Cần truyền --config hoặc --exp")
    cfg = resolve_cli_config(args.config, args.exp)

    out_dir = Path(cfg["paths"]["results_dir"]) / cfg["experiment"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = summary_tables(cfg, group_by=args.group_by or None)
    main_cols = ["method", "n"] + MAIN_COLS + ["context_tokens", "retrieval_ms_p50", "generation_ms_p50"]
    cost_cols = ["method", "index_s", "index_llm_calls", "index_llm_in_tok", "index_llm_out_tok", "index_mb"]
    grouped_cols = ["method", args.group_by, "n", "em", "f1", "evidence_recall", "evidence_all"]

    md_parts = [
        f"# Kết quả thực nghiệm: `{cfg['experiment']}`\n",
        "## 1. Chất lượng truy hồi & sinh câu trả lời\n",
        to_markdown(tables["main"], main_cols),
        "## 2. Chi phí lập chỉ mục\n",
        to_markdown(tables["cost"], cost_cols),
    ]
    tex_parts = [
        "% Bảng chất lượng chính\n" + to_latex(tables["main"], main_cols),
        "% Bảng chi phí lập chỉ mục\n" + to_latex(tables["cost"], cost_cols),
    ]

    sec_idx = 3
    has_real_groups = bool(tables["grouped"] and any(str(r.get(args.group_by)) != "None" for r in tables["grouped"]))
    if has_real_groups:
        md_parts.extend([
            f"## {sec_idx}. Phân tích theo `{args.group_by}`\n",
            to_markdown(tables["grouped"], grouped_cols),
        ])
        tex_parts.append(f"% Bảng phân tích theo {args.group_by}\n" + to_latex(tables["grouped"], grouped_cols))
        sec_idx += 1

    judge_md = load_judge_rows(out_dir, bold_overall=True)
    if judge_md:
        judge_tex = load_judge_rows(out_dir, bold_overall=False)
        md_parts.extend([
            f"## {sec_idx}. Chấm cặp LLM-as-a-Judge (Win-rate)\n",
            to_markdown(judge_md, JUDGE_COLS),
        ])
        tex_parts.append("% Bảng chấm cặp LLM-as-a-Judge (Win-rate)\n" + to_latex(judge_tex, JUDGE_COLS))

    md_text = "\n".join(md_parts)
    tex_text = "\n".join(tex_parts)

    (out_dir / "summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "summary.tex").write_text(tex_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()

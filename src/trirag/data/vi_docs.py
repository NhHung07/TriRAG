"""Tài liệu tiếng Việt cho demo (VD đề cương môn học dạng PDF 50–70 trang).

Trích văn bản theo trang (PyMuPDF), chuẩn hoá Unicode NFC, cắt theo đề mục
(Chương / Bài / Mục / 1.2.3 ...) rồi theo số token. Mỗi chunk giữ tên file + số trang để trích dẫn.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from ..utils import count_tokens
from .chunking import split_text
from .schema import Dataset, Document, QAExample

HEADING_RE = re.compile(
    r"^\s*((CHƯƠNG|Chương|PHẦN|Phần|BÀI|Bài|MỤC|Mục|TUẦN|Tuần)\s+[\dIVXLC]+\b"
    r"|\d{1,2}(\.\d{1,2}){0,3}\.?\s+[A-ZÀ-Ỹ])"
)


def _norm(text: str) -> str:
    """Chuẩn hoá văn bản tiếng Việt về Unicode NFC và gom khoảng trắng thừa."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def _read_pages(path: Path) -> list[tuple[int, str]]:
    """Đọc nội dung theo từng trang PDF (qua PyMuPDF) hoặc coi file text/markdown là 1 trang."""
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        with fitz.open(path) as pdf:
            return [(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]
    return [(1, path.read_text(encoding="utf-8"))]


def is_heading(line: str) -> bool:
    """Nhận diện dòng tiêu đề đề mục tiếng Việt (Chương/Phần/Bài/Mục/Tuần hoặc đánh số phân cấp)."""
    return len(line) <= 120 and bool(HEADING_RE.match(line))


def _chunk_lines(
    lines: list[tuple[int, str]], max_tokens: int, overlap_tokens: int = 0
) -> list[tuple[str, list[int]]]:
    """Gom các dòng (page_no, line) thành các chunk text kèm danh sách trang chính xác."""
    items: list[tuple[int, str]] = []
    for page_no, line in lines:
        tok = count_tokens(line)
        if tok > max_tokens:
            sub = split_text(line, max_tokens, overlap_tokens=0)
            for s in sub:
                items.append((page_no, s))
        else:
            items.append((page_no, line))

    chunks: list[tuple[str, list[int]]] = []
    cur_lines: list[str] = []
    cur_pages: list[int] = []
    cur_tok = 0

    for page_no, text in items:
        tok = count_tokens(text)
        if cur_lines and cur_tok + tok > max_tokens:
            chunks.append(("\n".join(cur_lines), sorted(set(cur_pages))))
            if overlap_tokens > 0:
                # Giữ cả dòng lẫn số trang tương ứng khi trích phần gối đầu cho chunk kế tiếp
                keep_lines: list[str] = []
                keep_pages: list[int] = []
                kt = 0
                for pl, pp in reversed(list(zip(cur_lines, cur_pages))):
                    kt += count_tokens(pl)
                    if kt > overlap_tokens:
                        break
                    keep_lines.insert(0, pl)
                    keep_pages.insert(0, pp)
                cur_lines = keep_lines
                cur_pages = keep_pages
                cur_tok = sum(count_tokens(l) for l in cur_lines)
            else:
                cur_lines, cur_pages, cur_tok = [], [], 0
        cur_lines.append(text)
        cur_pages.append(page_no)
        cur_tok += tok

    if cur_lines:
        chunks.append(("\n".join(cur_lines), sorted(set(cur_pages))))
    return chunks


def load_vi_documents(input_dir: str | Path, max_tokens: int = 400, overlap_tokens: int = 50) -> list[Document]:
    """Đọc toàn bộ PDF/TXT/MD trong ``input_dir``, tách theo đề mục và cắt thành chunk kèm số trang."""
    input_dir = Path(input_dir)
    files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"})
    docs: list[Document] = []
    for f in files:
        sections: list[tuple[str, list[tuple[int, str]]]] = [("", [])]
        for page_no, page_text in _read_pages(f):
            for line in page_text.splitlines():
                line = _norm(line)
                if not line or re.fullmatch(r"\d{1,3}", line):  # bỏ dòng trống / số trang đơn lẻ
                    continue
                if is_heading(line):
                    sections.append((line, []))
                sections[-1][1].append((page_no, line))
        idx = 0
        for heading, lines in sections:
            if not lines:
                continue
            for chunk_text, chunk_pages in _chunk_lines(lines, max_tokens, overlap_tokens):
                docs.append(
                    Document(
                        doc_id=f"{f.stem}#{idx:04d}",
                        title=f"{f.stem} — {heading}" if heading else f.stem,
                        text=chunk_text,
                        meta={"file": f.name, "pages": chunk_pages, "section": heading},
                    )
                )
                idx += 1
    return docs


def load_vi_questions(path: str | Path) -> list[QAExample]:
    """File JSONL do nhóm tự soạn: {"question": ..., "answers": [...], "gold_doc_ids": [...] (tuỳ chọn)}."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            d = json.loads(line)
            out.append(QAExample(d.get("qid", f"vi-{i:03d}"), d["question"], d.get("answers", []), d.get("gold_doc_ids", [])))
    return out


def load_vi(input_dir, questions_path=None, max_tokens=400, overlap_tokens=50) -> Dataset:
    """Nạp bộ tài liệu tiếng Việt và danh sách câu hỏi demo (nếu có)."""
    docs = load_vi_documents(input_dir, max_tokens, overlap_tokens)
    qs = load_vi_questions(questions_path) if questions_path else []
    return Dataset("vi_docs", qs, {"all": docs})

"""QASPER — tái lập RAPTOR trên bài báo khoa học NLP (mỗi bài báo là một kho tài liệu riêng).

Tải dữ liệu: https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
(dùng file ``qasper-dev-v0.3.json``).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .schema import Dataset, Document, QAExample


def _norm_ws(text: str) -> str:
    """Chuẩn hoá khoảng trắng liên tiếp thành một dấu cách đơn để khớp chuỗi ổn định."""
    return " ".join((text or "").split())


def _answer_strings(qa: dict) -> list[str]:
    """Trích và khử trùng danh sách đáp án tham chiếu từ 4 định dạng trả lời của QASPER."""
    out = []
    for a in qa.get("answers", []):
        ans = a["answer"]
        if ans.get("unanswerable"):
            out.append("unanswerable")
        elif ans.get("extractive_spans"):
            out.append(", ".join(ans["extractive_spans"]))
        elif ans.get("yes_no") is not None:
            out.append("yes" if ans["yes_no"] else "no")
        elif ans.get("free_form_answer"):
            out.append(ans["free_form_answer"])
    return list(dict.fromkeys(out))


def _build_paper_docs(pid: str, paper: dict) -> tuple[list[Document], dict[str, str], dict[str, str], dict[str, str]]:
    """Tạo danh sách Document cho 1 bài báo kèm bảng tra cứu đoạn văn, chú thích bảng/hình và tiêu đề mục."""
    title = paper.get("title", pid)
    docs: list[Document] = []
    norm_to_id: dict[str, str] = {}
    fig_to_id: dict[str, str] = {}
    sec_to_first_id: dict[str, str] = {}
    # Một số mục cha trong QASPER chỉ có tiêu đề mà không có đoạn văn trực tiếp;
    # gán tạm vào hàng đợi để trỏ tới đoạn văn đầu tiên của mục con kế tiếp.
    pending_empty_secs: list[str] = []

    abstract = (paper.get("abstract") or "").strip()
    if abstract:
        abs_doc = Document(f"{pid}#abs", f"{title} — Abstract", abstract)
        docs.append(abs_doc)
        norm_to_id.setdefault(_norm_ws(abstract), abs_doc.doc_id)

    for si, sec in enumerate(paper.get("full_text", [])):
        sec_title = (sec.get("section_name") or "").strip()
        sec_norm = _norm_ws(sec_title)
        first_doc_id: str | None = None
        for pi, para in enumerate(sec.get("paragraphs", [])):
            clean = (para or "").strip()
            if not clean:
                continue
            doc = Document(f"{pid}#s{si}p{pi}", f"{title} — {sec_title}", clean)
            docs.append(doc)
            norm_to_id.setdefault(_norm_ws(clean), doc.doc_id)
            if first_doc_id is None:
                first_doc_id = doc.doc_id
        if first_doc_id is not None:
            if sec_norm:
                sec_to_first_id.setdefault(sec_norm, first_doc_id)
            for pending in pending_empty_secs:
                sec_to_first_id.setdefault(pending, first_doc_id)
            pending_empty_secs.clear()
        elif sec_norm:
            pending_empty_secs.append(sec_norm)

    # Đưa chú thích hình/bảng vào kho tài liệu để hỗ trợ bằng chứng dạng `FLOAT SELECTED:`
    for fi, fig in enumerate(paper.get("figures_and_tables", [])):
        cap = (fig.get("caption") or "").strip()
        if not cap:
            continue
        fig_doc = Document(f"{pid}#fig{fi}", f"{title} — Figure/Table", cap)
        docs.append(fig_doc)
        cap_norm = _norm_ws(cap)
        fig_to_id.setdefault(cap_norm, fig_doc.doc_id)
        norm_to_id.setdefault(cap_norm, fig_doc.doc_id)

    return docs, norm_to_id, fig_to_id, sec_to_first_id


def _resolve_evidence_ids(
    raw_evidence: list[str],
    norm_to_id: dict[str, str],
    fig_to_id: dict[str, str],
    sec_to_first_id: dict[str, str],
) -> list[str]:
    """Ánh xạ chuỗi bằng chứng thô của QASPER (đoạn văn, ``FLOAT SELECTED:``, tiêu đề mục) về ``doc_id``."""
    matched: set[str] = set()
    for ev in raw_evidence:
        ev_norm = _norm_ws(ev)
        if not ev_norm:
            continue
        if ev_norm in norm_to_id:
            matched.add(norm_to_id[ev_norm])
        elif ev_norm.startswith("FLOAT SELECTED:"):
            cap_norm = _norm_ws(ev_norm[len("FLOAT SELECTED:") :])
            if cap_norm in fig_to_id:
                matched.add(fig_to_id[cap_norm])
            elif cap_norm in norm_to_id:
                matched.add(norm_to_id[cap_norm])
        elif ev_norm in sec_to_first_id:
            matched.add(sec_to_first_id[ev_norm])
    return sorted(matched)


def load_qasper(
    path: str | Path,
    n_papers: int = 15,
    seed: int = 42,
    max_questions: int | None = 100,
    skip_unanswerable: bool = True,
) -> Dataset:
    """Nạp bộ dữ liệu QASPER với mỗi bài báo là một kho tài liệu riêng (``corpus_id = paper_id``).

    Args:
        path: Đường dẫn file ``qasper-dev-v0.3.json``.
        n_papers: Số bài báo lấy mẫu.
        seed: Hạt giống ngẫu nhiên khi chọn bài báo và xáo trộn câu hỏi.
        max_questions: Số câu hỏi tối đa giữ lại (``None`` để lấy toàn bộ).
        skip_unanswerable: Bỏ qua các câu hỏi mà mọi đáp án đều đánh dấu ``unanswerable``.

    Returns:
        :class:`Dataset` QASPER kèm ``corpora`` tách riêng theo từng bài báo được dùng.
    """
    raw: dict = json.loads(Path(path).read_text(encoding="utf-8"))
    rng = random.Random(seed)

    def usable(qa: dict) -> bool:
        """Kiểm tra câu hỏi có đáp án hợp lệ (và không phải unanswerable nếu đang lọc)."""
        ans = _answer_strings(qa)
        return bool(ans) and not (skip_unanswerable and all(a == "unanswerable" for a in ans))

    candidates = sorted(pid for pid, p in raw.items() if any(usable(q) for q in p.get("qas", [])))
    paper_ids = rng.sample(candidates, min(n_papers, len(candidates)))

    corpora: dict[str, list[Document]] = {}
    examples: list[QAExample] = []
    for pid in paper_ids:
        paper = raw[pid]
        docs, norm_to_id, fig_to_id, sec_to_first_id = _build_paper_docs(pid, paper)
        corpora[pid] = docs
        for qa in paper.get("qas", []):
            if not usable(qa):
                continue
            ans = _answer_strings(qa)
            if skip_unanswerable:
                ans = [a for a in ans if a != "unanswerable"]
            raw_evs = [e for a in qa["answers"] for e in a["answer"].get("evidence", []) if e and e.strip()]
            evidence = _resolve_evidence_ids(raw_evs, norm_to_id, fig_to_id, sec_to_first_id)
            examples.append(
                QAExample(
                    qa["question_id"],
                    qa["question"],
                    ans,
                    evidence,
                    corpus_id=pid,
                    meta={"paper": pid, "n_evidence_raw": len(raw_evs), "n_evidence_matched": len(evidence)},
                )
            )
    rng.shuffle(examples)
    if max_questions:
        examples = examples[:max_questions]
        # Chỉ giữ lại các bài báo có câu hỏi xuất hiện trong lát cắt cuối cùng
        keep = {e.corpus_id for e in examples}
        corpora = {k: v for k, v in corpora.items() if k in keep}
    return Dataset("qasper", examples, corpora)

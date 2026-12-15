"""Độ đo đánh giá.

* Câu trả lời: Exact Match, token-F1 — chuẩn hoá theo script chính thức của HotpotQA/SQuAD
  (lấy max trên các đáp án tham chiếu).
* Truy hồi (theo id tài liệu nguồn): Recall@k, All-Recall@k (đủ mọi tài liệu vàng — quan trọng
  với câu hỏi multi-hop), MRR, nDCG@k (quan hệ nhị phân).
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Chuẩn hoá chuỗi đáp án theo chuẩn HotpotQA/SQuAD (chữ thường, bỏ dấu câu, mạo từ a/an/the)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold: str) -> float:
    """Trả về ``1.0`` nếu ``prediction`` khớp chính xác ``gold`` sau chuẩn hoá, ngược lại ``0.0``."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    """Tính Token-F1 theo script chính thức HotpotQA (xử lý đặc biệt ``yes``/``no``/``noanswer``).

    Args:
        prediction: Câu trả lời dự đoán của mô hình.
        gold: Một đáp án tham chiếu chuẩn.

    Returns:
        Điểm F1 ở mức token trong đoạn ``[0.0, 1.0]``.
    """
    p, g = normalize_answer(prediction), normalize_answer(gold)
    special = {"yes", "no", "noanswer"}
    if (p in special or g in special) and p != g:
        return 0.0
    p_toks, g_toks = p.split(), g.split()
    common = Counter(p_toks) & Counter(g_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p_toks), same / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def max_over_golds(fn, prediction: str, golds: list[str]) -> float:
    """Lấy giá trị lớn nhất của độ đo ``fn`` trên toàn bộ các đáp án tham chiếu ``golds``."""
    return max((fn(prediction, g) for g in golds), default=0.0)


def answer_metrics(prediction: str, golds: list[str]) -> dict[str, float]:
    """Tính cặp độ đo chất lượng câu trả lời ``em`` và ``f1`` trên danh sách đáp án chuẩn."""
    return {"em": max_over_golds(exact_match, prediction, golds), "f1": max_over_golds(f1_score, prediction, golds)}


# ---------------- truy hồi ----------------


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Tỷ lệ tài liệu vàng xuất hiện trong ``top-k`` kết quả truy hồi."""
    if not gold:
        return float("nan")
    top = set(ranked[:k])
    return sum(1 for g in set(gold) if g in top) / len(set(gold))


def all_recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Trả về ``1.0`` nếu TOÀN BỘ tài liệu vàng nằm trong ``top-k``, ngược lại ``0.0``."""
    if not gold:
        return float("nan")
    return float(set(gold) <= set(ranked[:k]))


def mrr(ranked: list[str], gold: list[str]) -> float:
    """Mean Reciprocal Rank: nghịch đảo vị trí đầu tiên xuất hiện một tài liệu vàng."""
    if not gold:
        return float("nan")
    g = set(gold)
    for i, d in enumerate(ranked):
        if d in g:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain ở mức ``k`` với nhãn liên quan nhị phân."""
    if not gold:
        return float("nan")
    g = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in g)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg if idcg else 0.0


def retrieval_metrics(ranked: list[str], context_doc_ids: list[str], gold: list[str], ks=(2, 5, 10)) -> dict:
    """Tính toàn bộ độ đo truy hồi theo ``ranked`` và ``context_doc_ids`` thực tế đưa vào LLM.

    ``evidence_recall`` (tính trên ngữ cảnh đã đóng gói) là độ đo chính để so sánh giữa các
    phương pháp trả về đơn vị khác nhau (chunk / tóm tắt / thực thể / đường đi đồ thị).
    """
    out = {
        "evidence_recall": recall_at_k(context_doc_ids, gold, len(context_doc_ids) or 1),
        "evidence_all": all_recall_at_k(context_doc_ids, gold, len(context_doc_ids) or 1),
        "mrr": mrr(ranked, gold),
    }
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        out[f"all_recall@{k}"] = all_recall_at_k(ranked, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
    return out

"""Giao diện Demo Chatbot Hỏi Đáp TriRAG (Streamlit).

Chạy ứng dụng:
    uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import gc
import html
import importlib
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import trirag.embeddings as _trirag_embeddings
import trirag.llm.gemini as _trirag_gemini
import trirag.retrievers.hybrid as _trirag_hybrid
import trirag.utils as _trirag_utils

# Đảm bảo tiến trình Streamlit đang chạy lâu dài tự nạp lại các module mới sửa trên đĩa
if not hasattr(_trirag_utils, "sync_dotenv_keys"):
    importlib.reload(_trirag_utils)
if not hasattr(_trirag_gemini, "_is_invalid_api_key_error"):
    importlib.reload(_trirag_gemini)
if not hasattr(_trirag_embeddings, "_CPU_FALLBACK_ENABLED"):
    importlib.reload(_trirag_embeddings)
if not hasattr(_trirag_hybrid, "clear_rerankers"):
    for _rr in list(getattr(_trirag_hybrid, "_RERANKERS", {}).values()):
        _m = getattr(_rr, "model", None)
        if _m is not None and hasattr(_m, "to"):
            try:
                _m.to("cpu")
            except Exception:
                pass
    if hasattr(_trirag_hybrid, "_RERANKERS"):
        _trirag_hybrid._RERANKERS.clear()
    gc.collect()
    try:
        import torch as _torch

        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass
    importlib.reload(_trirag_hybrid)
    st.cache_resource.clear()

from trirag.config import load_config
from trirag.data.io import build_dataset, load_processed, processed_dir, save_dataset
from trirag.data.schema import QAExample
from trirag.eval.metrics import answer_metrics, retrieval_metrics
from trirag.eval.runner import ExperimentRunner
from trirag.eval.summary import MAIN_COLS, summary_tables, to_markdown
from trirag.generation import Generator, pack_context
from trirag.llm.gemini import collect_gemini_keys
from trirag.retrievers import Retriever
from trirag.utils import PROJECT_ROOT, load_env, sha256, sync_dotenv_keys

load_env()

st.set_page_config(
    page_title="TriRAG — Hỏi Đáp Tài Liệu & So Sánh Truy Hồi",
    page_icon="🔎",
    layout="wide",
)

CONFIG_FILES = {
    "Demo Đề cương môn học (Tiếng Việt)": PROJECT_ROOT / "configs" / "demo_vi.yaml",
    "So sánh chung — HotpotQA": PROJECT_ROOT / "configs" / "hotpot_common.yaml",
    "Tái lập RAPTOR — QASPER": PROJECT_ROOT / "configs" / "repro_raptor_qasper.yaml",
    "Tái lập LightRAG — UltraDomain": PROJECT_ROOT / "configs" / "repro_lightrag_ud.yaml",
    "Tái lập SG-RAG — FB-ERQA": PROJECT_ROOT / "configs" / "repro_sgrag_erqa.yaml",
}

METHOD_DISPLAY = {
    "bm25": "BM25",
    "dense": "Dense (bge-m3)",
    "hybrid": "Hybrid + Rerank",
    "raptor": "RAPTOR (collapsed)",
    "raptor_hybrid": "RAPTOR (hybrid)",
    "raptor_traversal": "RAPTOR (traversal)",
    "lightrag": "LightRAG (hybrid)",
    "lightrag_local": "LightRAG (local)",
    "lightrag_global": "LightRAG (global)",
    "lightrag_naive": "LightRAG (naive)",
    "sgrag": "SG-RAG",
}

KIND_STYLE = {
    "chunk": ("#1D4ED8", "#DBEAFE", "Đoạn văn"),
    "summary": ("#B45309", "#FEF3C7", "Tóm tắt"),
    "relation": ("#047857", "#D1FAE5", "Quan hệ KG"),
    "entity": ("#6D28D9", "#EDE9FE", "Thực thể KG"),
    "path": ("#BE123C", "#FFE4E6", "Đường đi đồ thị"),
}

_CUSTOM_CSS = """
<style>
.trirag-hero {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.12), rgba(5, 150, 105, 0.10));
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 14px;
    padding: 1.15rem 1.4rem;
    margin-bottom: 1rem;
}
.trirag-hero h1 {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
}
.trirag-hero p {
    margin: 0.35rem 0 0.7rem 0;
    opacity: 0.88;
    font-size: 0.95rem;
}
.trirag-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
}
.trirag-pill {
    display: inline-block;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.28);
}
.trirag-answer-card {
    background: rgba(14, 165, 233, 0.08);
    border-left: 4px solid #0284C7;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin: 0.5rem 0 0.9rem 0;
    line-height: 1.6;
}
.trirag-cite {
    display: inline-block;
    padding: 0 0.32rem;
    margin: 0 0.08rem;
    border-radius: 5px;
    font-size: 0.82em;
    font-weight: 700;
    color: #1D4ED8;
    background: #DBEAFE;
}
.trirag-badge {
    display: inline-block;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    margin-right: 0.4rem;
}
.trirag-gold-badge {
    display: inline-block;
    padding: 0.14rem 0.55rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #92400E;
    background: #FEF3C7;
}
.trirag-side-box {
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 10px;
    padding: 0.65rem 0.8rem;
    margin: 0.45rem 0 0.75rem 0;
    font-size: 0.86rem;
    line-height: 1.55;
}
</style>
"""


def _inject_styles() -> None:
    """Chèn CSS tuỳ chỉnh và phần đầu trang giới thiệu kiến trúc TriRAG."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    pills = "".join(
        f'<span class="trirag-pill">{m}</span>'
        for m in ("BM25", "Dense bge-m3", "Hybrid + Rerank", "RAPTOR", "LightRAG", "SG-RAG")
    )
    st.markdown(
        '<div class="trirag-hero">'
        "<h1>🔎 TriRAG — Hỏi Đáp Tài Liệu &amp; So Sánh Truy Hồi Tri Thức</h1>"
        "<p>Nhóm 6 NLP · Giao diện truy hồi thống nhất theo ngân sách token cố định, hỗ trợ trích dẫn nguồn &amp; đối chiếu trực tiếp.</p>"
        f'<div class="trirag-pills">{pills}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Đang nạp cấu hình & kho tài liệu...")
def get_runner(config_path: str) -> ExperimentRunner:
    """Khởi tạo và cache :class:`ExperimentRunner` theo file YAML cấu hình (tự tiền xử lý nếu thiếu)."""
    cfg = load_config(config_path)
    pdir = processed_dir(cfg)
    if not (pdir / "meta.json").exists():
        ds = build_dataset(cfg)
        save_dataset(ds, pdir)
    else:
        ds = load_processed(pdir)
    return ExperimentRunner(cfg, dataset=ds)


def _is_method_ready(runner: ExperimentRunner, method: str, corpus_id: str) -> bool:
    """Kiểm tra chỉ mục của ``method`` (hoặc chỉ mục dùng chung ``share_index_from``) đã dựng xong trên đĩa chưa."""
    if Retriever.is_built(runner.index_dir(method, corpus_id)):
        return True
    share = (runner.method_params(method) or {}).get("share_index_from")
    return bool(share and Retriever.is_built(runner.index_dir(share, corpus_id)))


@st.cache_resource(show_spinner=False)
def get_cached_retriever(_runner: ExperimentRunner, config_path: str, method: str, corpus_id: str) -> Retriever:
    """Nạp và giữ retriever đã dựng trong bộ nhớ đệm Streamlit; tự dựng chỉ mục gốc nếu dùng ``share_index_from``."""
    _ = config_path  # tham số khoá cache theo bộ cấu hình
    docs = _runner.dataset.corpora[corpus_id]
    params = _runner.method_params(method)
    share = params.get("share_index_from")
    # Nếu phương pháp dùng chung chỉ mục từ phương pháp gốc mà gốc chưa dựng thì dựng gốc trước
    if share and share in _runner.cfg.get("methods", {}) and not Retriever.is_built(_runner.index_dir(share, corpus_id)):
        _runner.get_retriever(share, corpus_id, docs)
    return _runner.get_retriever(method, corpus_id, docs)


def _format_method_label(runner: ExperimentRunner, method: str, corpus_id: str) -> str:
    """Định dạng nhãn hiển thị phương pháp kèm trạng thái sẵn sàng của chỉ mục."""
    base = METHOD_DISPLAY.get(method, method)
    return f"✅ {base}" if _is_method_ready(runner, method, corpus_id) else f"⚡ {base}"


def _format_answer_html(text: str) -> str:
    """Escape HTML câu trả lời và tô nổi bật các ký hiệu trích dẫn dạng ``[1]``, ``[2]``."""
    safe = html.escape(text).replace("\n", "<br>")
    return re.sub(r"\[(\d+)\]", r'<span class="trirag-cite">[\1]</span>', safe)


def _normalize_q(text: str) -> str:
    """Chuẩn hoá khoảng trắng & chữ thường để đối chiếu câu hỏi ổn định."""
    return " ".join(text.strip().split()).lower()


def _resolve_corpus_id(preferred: str, corpus_ids: list[str]) -> str:
    """Đảm bảo ``corpus_id`` luôn nằm trong danh sách kho hợp lệ hiện tại."""
    return preferred if preferred in corpus_ids else corpus_ids[0]


def _render_judge_charts(judge_df: pd.DataFrame) -> None:
    """Vẽ biểu đồ tỷ lệ thắng A vs B theo từng cặp so sánh LLM-as-a-Judge."""
    pairs = list(dict.fromkeys(judge_df["Cặp so sánh (A vs B)"]))
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.5 * len(pairs), 3.6), squeeze=False)
    for idx, pair in enumerate(pairs):
        ax = axes[0][idx]
        sub = judge_df[judge_df["Cặp so sánh (A vs B)"] == pair].copy()
        sub["Tiêu chí"] = sub["Tiêu chí"].str.replace("**", "", regex=False)
        sub = sub.iloc[::-1].reset_index(drop=True)
        pair_clean = pair.replace("`", "")
        parts = [p.strip() for p in pair_clean.split(" vs ", 1)]
        label_a = METHOD_DISPLAY.get(parts[0], parts[0]) if len(parts) == 2 else "Phương pháp A"
        label_b = METHOD_DISPLAY.get(parts[1], parts[1]) if len(parts) == 2 else "Phương pháp B"

        a_vals = pd.to_numeric(sub["A win (%)"], errors="coerce").fillna(0.0)
        b_vals = pd.to_numeric(sub["B win (%)"], errors="coerce").fillna(0.0)
        y = range(len(sub))
        ax.barh(y, a_vals, height=0.52, color="#059669", label=label_a)
        ax.barh(y, b_vals, left=a_vals, height=0.52, color="#3B82F6", label=label_b)
        ax.axvline(50, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.7)
        for yi, a_val, b_val in zip(y, a_vals, b_vals):
            ax.text(a_val / 2, yi, f"{a_val:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax.text(a_val + b_val / 2, yi, f"{b_val:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        ax.set_yticks(list(y))
        ax.set_yticklabels(sub["Tiêu chí"])
        ax.set_xlim(0, 102)
        ax.set_xlabel("Tỷ lệ thắng (%)")
        ax.set_title(pair_clean)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _find_matching_example(examples: list[QAExample], question: str, corpus_id: str) -> QAExample | None:
    """Tìm câu hỏi mẫu tương ứng trong dataset để đối chiếu đáp án chuẩn và tài liệu vàng."""
    q_norm = _normalize_q(question)
    if not q_norm:
        return None
    for ex in examples:
        if ex.corpus_id == corpus_id and _normalize_q(ex.question) == q_norm:
            return ex
    for ex in examples:
        if _normalize_q(ex.question) == q_norm:
            return ex
    return None


def _build_ground_truth_eval(ex: QAExample | None, res, packed, answer) -> dict | None:
    """Tính nhanh các độ đo đối chiếu ``Evidence Recall``, ``EM``, ``F1`` nếu câu hỏi có nhãn vàng."""
    if ex is None or (not ex.gold_doc_ids and not ex.answers):
        return None
    rm = retrieval_metrics(res.ranked_doc_ids(), packed.doc_ids, ex.gold_doc_ids) if ex.gold_doc_ids else {}
    am = answer_metrics(answer.text, ex.answers) if (answer is not None and ex.answers) else {}
    return {
        "answers": ex.answers,
        "gold_doc_ids": ex.gold_doc_ids,
        "meta": ex.meta,
        **rm,
        **am,
    }


def _parse_md_tables(md_path: Path) -> dict[str, pd.DataFrame]:
    """Đọc các bảng Markdown từ ``summary.md`` thành dictionary ``{tiêu_đề: DataFrame}``."""
    if not md_path.exists():
        return {}
    sections: dict[str, pd.DataFrame] = {}
    cur_title = "main"
    lines = md_path.read_text(encoding="utf-8").splitlines()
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
                if col not in ("method", "type", "Cặp so sánh (A vs B)", "Tiêu chí", "Baseline", "Đủ bằng chứng trong top 5"):
                    def _num(v: str):
                        """Chuyển chuỗi số bảng Markdown (kể cả in đậm ``**53.2**``) sang float."""
                        s = str(v).strip().strip("*_`%").replace(",", "")
                        if s in {"", "–", "--", "None", "nan"}:
                            return float("nan")
                        try:
                            return float(s)
                        except ValueError:
                            return v

                    df[col] = df[col].map(_num)
            sections[cur_title] = df
            continue
        i += 1
    return sections


def _tables_to_main_df(rows: list[dict]) -> pd.DataFrame:
    """Chuyển danh sách hàng tổng hợp từ ``summary_tables`` về thang phần trăm đồng nhất với ``summary.md``."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in df.columns:
        if col in ("em", "f1", "mrr") or col.startswith(("recall@", "all_recall@", "ndcg@", "evidence_")):
            df[col] = df[col] * 100.0
    return df


def _render_benchmark_chart(main_df: pd.DataFrame, judge_df: pd.DataFrame | None = None) -> None:
    """Vẽ biểu đồ cột ngang trực quan cho bảng kết quả thực nghiệm (Retrieval/F1 hoặc Judge Win-rate)."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.grid": True, "grid.alpha": 0.35})

    if judge_df is not None and not judge_df.empty and {"Cặp so sánh (A vs B)", "Tiêu chí", "A win (%)", "B win (%)"}.issubset(judge_df.columns):
        _render_judge_charts(judge_df)
        return

    has_ret = {"evidence_recall", "evidence_all"}.issubset(main_df.columns) and main_df["evidence_recall"].notna().any()
    has_gen = {"em", "f1"}.issubset(main_df.columns) and main_df["f1"].notna().any()
    if not has_ret and not has_gen:
        return

    ncols = int(has_ret) + int(has_gen)
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, max(3.4, 0.45 * len(main_df) + 1.4)), squeeze=False)
    col_idx = 0
    if has_ret:
        ax = axes[0][col_idx]
        col_idx += 1
        d = main_df.dropna(subset=["evidence_recall"]).iloc[::-1].reset_index(drop=True)
        y = range(len(d))
        h = 0.36
        ax.barh([i + h / 2 for i in y], d["evidence_recall"], height=h, color="#2563EB", label="Evidence Recall (%)")
        if "evidence_all" in d.columns:
            ax.barh([i - h / 2 for i in y], d["evidence_all"].fillna(0), height=h, color="#10B981", label="All-Evidence Recall (%)")
        for i, v in enumerate(d["evidence_recall"]):
            ax.text(v + 1.0, i + h / 2, f"{v:.1f}", va="center", fontsize=8.2)
        ax.set_yticks(list(y))
        ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in d["method"]])
        ax.set_xlim(0, 112)
        ax.set_xlabel("Điểm (%)")
        ax.set_title("Chất lượng Truy hồi")
        ax.legend(loc="lower right", fontsize=8.5)

    if has_gen:
        ax = axes[0][col_idx]
        d = main_df.dropna(subset=["f1"]).iloc[::-1].reset_index(drop=True)
        y = range(len(d))
        h = 0.36
        ax.barh([i + h / 2 for i in y], d["em"].fillna(0), height=h, color="#0EA5E9", label="Exact Match (%)")
        ax.barh([i - h / 2 for i in y], d["f1"], height=h, color="#E11D48", label="Token F1 (%)")
        for i, v in enumerate(d["f1"]):
            ax.text(v + 1.0, i - h / 2, f"{v:.1f}", va="center", fontsize=8.2)
        ax.set_yticks(list(y))
        ax.set_yticklabels([METHOD_DISPLAY.get(m, m) for m in d["method"]])
        ax.set_xlim(0, 105)
        ax.set_xlabel("Điểm (%)")
        ax.set_title("Chất lượng Sinh câu trả lời")
        ax.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


_inject_styles()

def _sync_api_env_and_runner(runner: ExperimentRunner) -> list[str]:
    """Đồng bộ nóng danh sách key từ ``.env`` và làm mới LLM pool trong ``runner`` khi khoá thay đổi."""
    sync_dotenv_keys()
    try:
        api_keys = collect_gemini_keys()
    except RuntimeError:
        api_keys = []
    keys_sig = sha256("|".join(api_keys))[:12] if api_keys else "nokeys"
    if getattr(runner, "_keys_sig", None) != keys_sig:
        for attr in ("answer_llm", "index_llm", "judge_llm"):
            runner.c.__dict__.pop(attr, None)
        runner._keys_sig = keys_sig
    return api_keys


# ---------------- Thanh bên cấu hình & nạp tài liệu ----------------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    cfg_label = st.selectbox("Bộ dữ liệu / Cấu hình", list(CONFIG_FILES.keys()))
    cfg_path = str(CONFIG_FILES[cfg_label])
    runner = get_runner(cfg_path)
    api_keys = _sync_api_env_and_runner(runner)
    has_api_key = bool(api_keys)
    methods = list(runner.cfg["methods"].keys())
    sample_examples = runner.dataset.examples[:20]
    sample_questions = [ex.question for ex in sample_examples]
    example_by_q = {ex.question: ex for ex in sample_examples}
    corpus_ids = list(runner.dataset.corpora.keys())

    # Đồng bộ lại trạng thái ô nhập và kết quả khi người dùng chuyển sang bộ dữ liệu khác
    if st.session_state.get("_active_cfg") != cfg_path:
        st.session_state["_active_cfg"] = cfg_path
        first_q = sample_questions[0] if sample_questions else ""
        first_cid = sample_examples[0].corpus_id if sample_examples else corpus_ids[0]
        st.session_state["sample_single"] = first_q if first_q else "(Tự nhập câu hỏi bên dưới)"
        st.session_state["q_single"] = first_q
        st.session_state["cid_single"] = first_cid
        st.session_state["sample_cmp"] = first_q
        st.session_state["q_cmp"] = first_q
        st.session_state["cid_cmp"] = first_cid
        st.session_state.pop("last_single_result", None)
        st.session_state.pop("last_cmp_result", None)
    else:
        # Đảm bảo giá trị selectbox phương pháp & kho tài liệu luôn hợp lệ nếu danh sách thay đổi
        for m_key in ("method_single", "cmp_a", "cmp_b"):
            if st.session_state.get(m_key) not in methods:
                st.session_state.pop(m_key, None)
        for c_key in ("cid_single", "cid_cmp"):
            if st.session_state.get(c_key) not in corpus_ids:
                st.session_state[c_key] = corpus_ids[0]

    top_k = st.slider(
        "Số mục truy hồi (top-k)", min_value=1, max_value=10, value=int(runner.cfg["retrieval"]["top_k"])
    )
    budget = st.slider(
        "Ngân sách ngữ cảnh (tokens)",
        min_value=500,
        max_value=4000,
        value=int(runner.cfg["retrieval"]["context_token_budget"]),
        step=250,
    )
    # Tự động chuyển chế độ chỉ truy hồi khi trạng thái có/không có API key thay đổi
    if st.session_state.get("_had_api_key") != has_api_key:
        st.session_state["_had_api_key"] = has_api_key
        st.session_state["retrieval_only_chk"] = not has_api_key

    retrieval_only = st.checkbox(
        "Chỉ truy hồi (không gọi LLM sinh câu trả lời)",
        key="retrieval_only_chk",
        help="Bật khi chưa cấu hình GEMINI_API_KEY / GEMINI_API_KEYS hoặc muốn kiểm tra nhanh các đoạn truy hồi.",
    )

    # Thẻ tóm tắt trạng thái kho tài liệu & API (hiển thị số key còn sống nếu pool đã khởi tạo)
    ds_stats = runner.dataset.stats()
    cached_llm = runner.c.__dict__.get("answer_llm")
    slots = getattr(getattr(cached_llm, "backend", None), "_slots", None)
    if not has_api_key:
        api_badge = "⚠️ Chưa có API key"
    elif slots is not None:
        alive_cnt = sum(1 for s in slots if not s.dead)
        api_badge = f"🔑 {alive_cnt}/{len(slots)} Gemini key khả dụng"
    else:
        api_badge = f"🔑 {len(api_keys)} Gemini key"
    st.markdown(
        '<div class="trirag-side-box">'
        f"<b>Kho dữ liệu:</b> <code>{ds_stats['name']}</code><br>"
        f"• <b>{ds_stats['n_examples']}</b> câu hỏi · <b>{ds_stats['n_corpora']}</b> kho · <b>{ds_stats['n_docs']}</b> đoạn<br>"
        f"• <b>Model sinh:</b> <code>{runner.cfg['llm']['model']}</code><br>"
        f"• <b>Trạng thái API:</b> {api_badge}"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("🔄 Làm mới khoá API (.env)", use_container_width=True):
        sync_dotenv_keys()
        for attr in ("answer_llm", "index_llm", "judge_llm"):
            runner.c.__dict__.pop(attr, None)
        runner._keys_sig = None
        st.rerun()

    active_cid = _resolve_corpus_id(st.session_state.get("cid_single", corpus_ids[0]), corpus_ids)
    with st.expander("📦 Trạng thái chỉ mục trên đĩa", expanded=False):
        st.caption(f"Kho đang chọn: `{active_cid}` (✅ sẵn sàng · ⚡ tự dựng khi chạy)")
        for m in methods:
            icon = "✅" if _is_method_ready(runner, m, active_cid) else "⚡"
            st.markdown(f"- {icon} `{m}`")

    if runner.cfg["dataset"]["name"] == "vi_docs":
        st.divider()
        st.subheader("📄 Tải thêm tài liệu tiếng Việt")
        if "_upload_notice" in st.session_state:
            st.success(st.session_state.pop("_upload_notice"))
        uploaded = st.file_uploader("Chọn file .pdf / .md / .txt", type=["pdf", "md", "txt"], accept_multiple_files=True)
        if uploaded and st.button("Lưu & lập lại chỉ mục", use_container_width=True):
            vi_dir = PROJECT_ROOT / runner.cfg["dataset"]["input_dir"]
            vi_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded:
                (vi_dir / uf.name).write_bytes(uf.getvalue())
            ds = build_dataset(runner.cfg)
            save_dataset(ds, processed_dir(runner.cfg))
            # Xoá chỉ mục cũ trên đĩa để các retriever lập lại chỉ mục bao gồm tài liệu mới tải lên
            exp_idx_dir = Path(runner.cfg["paths"]["index_dir"]) / runner.cfg["experiment"]
            if exp_idx_dir.exists():
                shutil.rmtree(exp_idx_dir)
            st.cache_resource.clear()
            st.session_state.pop("last_single_result", None)
            st.session_state.pop("last_cmp_result", None)
            st.session_state["_upload_notice"] = f"Đã cập nhật {len(uploaded)} tài liệu ({ds.stats()['n_docs']} chunks) và làm mới chỉ mục."
            st.rerun()


def run_single_query(method: str, question: str, corpus_id: str = "all"):
    """Chạy truy hồi qua cache RAM, đóng gói ngữ cảnh theo ngân sách token và sinh câu trả lời."""
    retriever = get_cached_retriever(runner, cfg_path, method, corpus_id)
    res = retriever.retrieve(question, max(top_k, 10))
    ctx_items = res.items[:top_k] if getattr(retriever, "chunk_ranked", True) else res.items
    packed = pack_context(ctx_items, budget)
    answer = None
    if not retrieval_only:
        gcfg = runner.cfg["generation"]
        gen = Generator(runner.c.answer_llm, gcfg["prompt"], gcfg["max_tokens"], gcfg["temperature"])
        answer = gen.answer(question, packed)
    return res, packed, answer


def render_result(method: str, res, packed, answer, gt_eval: dict | None = None):
    """Hiển thị các chỉ số độ trễ, câu trả lời có tô trích dẫn, đối chiếu chuẩn và các đoạn nguồn."""
    st.markdown(f"#### Phương pháp: `{METHOD_DISPLAY.get(method, method)}`")
    cols = st.columns(3)
    cols[0].metric("Độ trễ truy hồi", f"{res.latency_s * 1000:.1f} ms")
    cols[1].metric("Ngữ cảnh đóng gói", f"{packed.n_tokens} tokens ({len(packed.items)} mục)")
    if answer is not None:
        cols[2].metric("Độ trễ sinh", f"{answer.latency_s * 1000:.1f} ms" + (" (cache)" if answer.cached else ""))
        st.markdown("**Câu trả lời:**")
        st.markdown(f'<div class="trirag-answer-card">{_format_answer_html(answer.text)}</div>', unsafe_allow_html=True)
    else:
        cols[2].metric("Chế độ", "Chỉ truy hồi")

    if gt_eval is not None:
        with st.expander("🎯 Đối chiếu với đáp án chuẩn & bằng chứng vàng", expanded=True):
            if gt_eval["answers"]:
                ans_str = " / ".join(f"`{a}`" for a in gt_eval["answers"])
                st.markdown(f"- **Đáp án tham chiếu:** {ans_str}")
            if gt_eval["gold_doc_ids"]:
                gold_str = ", ".join(f"`{g}`" for g in gt_eval["gold_doc_ids"])
                st.markdown(f"- **Tài liệu vàng ({len(gt_eval['gold_doc_ids'])}):** {gold_str}")
            metric_parts = []
            if "evidence_recall" in gt_eval:
                metric_parts.append(f"Evidence Recall: **{gt_eval['evidence_recall'] * 100:.1f}%**")
                metric_parts.append(f"All-Evidence: **{gt_eval['evidence_all'] * 100:.0f}%**")
            if "em" in gt_eval:
                metric_parts.append(f"EM: **{gt_eval['em'] * 100:.0f}%**")
                metric_parts.append(f"Token F1: **{gt_eval['f1'] * 100:.1f}%**")
            if metric_parts:
                st.markdown("- **Độ đo lượt chạy này:** " + " · ".join(metric_parts))

    gold_set = set(gt_eval["gold_doc_ids"]) if gt_eval else set()
    st.markdown("**Nguồn tham chiếu đã truy hồi:**")
    for idx, it in enumerate(packed.items, 1):
        pages = (it.meta or {}).get("pages")
        page_str = f" · Trang {pages[0]}–{pages[-1]}" if pages else ""
        src_str = ", ".join(it.source_doc_ids) if it.source_doc_ids else "N/A"
        is_gold = bool(gold_set and any(s in gold_set for s in it.source_doc_ids))
        gold_prefix = "⭐ " if is_gold else ""
        header = f"{gold_prefix}[{idx}] {it.title or src_str} ({it.kind}, score={it.score:.3f}{page_str})"
        fg, bg, kind_label = KIND_STYLE.get(it.kind, ("#334155", "#E2E8F0", it.kind))
        with st.expander(header, expanded=(idx <= 2)):
            badges_html = f'<span class="trirag-badge" style="color:{fg};background:{bg};">{html.escape(kind_label)}</span>'
            if is_gold:
                badges_html += '<span class="trirag-gold-badge">⭐ Khớp bằng chứng vàng</span>'
            st.markdown(badges_html, unsafe_allow_html=True)
            st.caption(f"ID nguồn: `{src_str}` · score = `{it.score:.4f}`{page_str}")
            st.write(it.text)


def _on_single_sample_change() -> None:
    """Đồng bộ ô nhập câu hỏi và kho tài liệu tương ứng khi chọn câu hỏi mẫu ở Tab 1."""
    sel = st.session_state.get("sample_single", "")
    if sel.startswith("("):
        st.session_state["q_single"] = ""
    else:
        st.session_state["q_single"] = sel
        if sel in example_by_q:
            st.session_state["cid_single"] = example_by_q[sel].corpus_id


def _on_cmp_sample_change() -> None:
    """Đồng bộ ô nhập câu hỏi so sánh và kho tài liệu tương ứng khi chọn câu hỏi mẫu ở Tab 2."""
    sel = st.session_state.get("sample_cmp", "")
    if sel:
        st.session_state["q_cmp"] = sel
        if sel in example_by_q:
            st.session_state["cid_cmp"] = example_by_q[sel].corpus_id


# ---------------- Bố cục 3 tab chức năng chính ----------------
tab_qa, tab_cmp, tab_bench = st.tabs([
    "💬 Hỏi đáp & Trích dẫn nguồn",
    "⚖️ So sánh trực tiếp 2 phương pháp",
    "📊 Bảng kết quả thực nghiệm",
])

# Tab 1: Hỏi đáp đơn lẻ kèm trích dẫn nguồn và đối chiếu chuẩn
with tab_qa:
    c1, c2 = st.columns([2.2, 1.0])
    with c1:
        st.selectbox(
            "Câu hỏi mẫu (tuỳ chọn):",
            ["(Tự nhập câu hỏi bên dưới)"] + sample_questions,
            key="sample_single",
            on_change=_on_single_sample_change,
        )
    with c2:
        cid_single = _resolve_corpus_id(st.session_state.get("cid_single", corpus_ids[0]), corpus_ids)
        method_single = st.selectbox(
            "Phương pháp truy hồi:",
            methods,
            index=min(2, len(methods) - 1),
            format_func=lambda m: _format_method_label(runner, m, cid_single),
            key="method_single",
        )
        if len(corpus_ids) > 1:
            cid_single = st.selectbox("Kho tài liệu:", corpus_ids, key="cid_single")

    question_single = st.text_input("Nhập câu hỏi:", key="q_single", placeholder="Nhập câu hỏi về kho tài liệu đang chọn...")
    if st.button("🚀 Truy hồi & Trả lời", type="primary", disabled=not question_single.strip()):
        clean_q = question_single.strip()
        try:
            with st.spinner(f"Đang chạy `{method_single}` trên kho `{cid_single}`..."):
                res, packed, ans = run_single_query(method_single, clean_q, cid_single)
            matched_ex = _find_matching_example(runner.dataset.examples, clean_q, cid_single)
            gt_eval = _build_ground_truth_eval(matched_ex, res, packed, ans)
            st.session_state["last_single_result"] = (method_single, res, packed, ans, gt_eval)
        except Exception as exc:
            st.error(f"Không thể hoàn tất truy vấn với `{method_single}`: {exc}")

    if "last_single_result" in st.session_state:
        m_s, r_s, p_s, a_s, gt_s = st.session_state["last_single_result"]
        render_result(m_s, r_s, p_s, a_s, gt_eval=gt_s)

# Tab 2: So sánh đối kháng song song 2 phương pháp trên cùng một câu hỏi
with tab_cmp:
    cid_cmp = _resolve_corpus_id(st.session_state.get("cid_cmp", corpus_ids[0]), corpus_ids)

    top_cmp_cols = st.columns([2.2, 1.0]) if len(corpus_ids) > 1 else [st.container()]
    with top_cmp_cols[0]:
        if sample_questions:
            st.selectbox(
                "Chọn nhanh câu hỏi mẫu để so sánh:",
                sample_questions,
                key="sample_cmp",
                on_change=_on_cmp_sample_change,
            )
    if len(corpus_ids) > 1:
        with top_cmp_cols[1]:
            cid_cmp = st.selectbox("Kho tài liệu so sánh:", corpus_ids, key="cid_cmp")

    col_a, col_b = st.columns(2)
    with col_a:
        m_a = st.selectbox(
            "Phương pháp A:",
            methods,
            index=0,
            format_func=lambda m: _format_method_label(runner, m, cid_cmp),
            key="cmp_a",
        )
    with col_b:
        default_b = next((i for i, m in enumerate(methods) if m in ("hybrid", "sgrag", "raptor", "lightrag_naive")), min(len(methods) - 1, 1))
        m_b = st.selectbox(
            "Phương pháp B:",
            methods,
            index=default_b,
            format_func=lambda m: _format_method_label(runner, m, cid_cmp),
            key="cmp_b",
        )
    if m_a == m_b:
        st.warning("Bạn đang chọn cùng một phương pháp cho cả A và B — hãy đổi một nhánh để đối chiếu khác biệt.")

    question_cmp = st.text_input("Câu hỏi so sánh:", key="q_cmp", placeholder="Nhập câu hỏi để đối chiếu song song A vs B...")
    if st.button("⚖️ Chạy so sánh song song", type="primary", disabled=not question_cmp.strip()):
        clean_cmp_q = question_cmp.strip()
        try:
            with st.spinner(f"Đang chạy `{m_a}` & `{m_b}` trên kho `{cid_cmp}`..."):
                ra, pa, aa = run_single_query(m_a, clean_cmp_q, cid_cmp)
                rb, pb, ab = run_single_query(m_b, clean_cmp_q, cid_cmp)
            matched_ex = _find_matching_example(runner.dataset.examples, clean_cmp_q, cid_cmp)
            gt_a = _build_ground_truth_eval(matched_ex, ra, pa, aa)
            gt_b = _build_ground_truth_eval(matched_ex, rb, pb, ab)
            st.session_state["last_cmp_result"] = (m_a, ra, pa, aa, gt_a, m_b, rb, pb, ab, gt_b)
        except Exception as exc:
            st.error(f"Không thể chạy so sánh `{m_a}` vs `{m_b}`: {exc}")

    if "last_cmp_result" in st.session_state:
        ma_r, ra, pa, aa, gta, mb_r, rb, pb, ab, gtb = st.session_state["last_cmp_result"]
        overlap = len(set(pa.doc_ids) & set(pb.doc_ids))
        faster = ma_r if ra.latency_s <= rb.latency_s else mb_r
        lat_diff_ms = abs(ra.latency_s - rb.latency_s) * 1000
        cmp_notes = [
            f"⚡ **`{faster}`** truy hồi nhanh hơn **{lat_diff_ms:.1f} ms**",
            f"🔗 Trùng nhau **{overlap}** nguồn tài liệu (`{len(pa.doc_ids)}` vs `{len(pb.doc_ids)}` doc)",
        ]
        if gta and gtb and "evidence_recall" in gta and "evidence_recall" in gtb:
            cmp_notes.append(
                f"🎯 Evidence Recall: `{ma_r}` **{gta['evidence_recall']*100:.1f}%** vs `{mb_r}` **{gtb['evidence_recall']*100:.1f}%**"
            )
        st.info(" · ".join(cmp_notes))

        col_left, col_right = st.columns(2)
        with col_left:
            render_result(ma_r, ra, pa, aa, gt_eval=gta)
        with col_right:
            render_result(mb_r, rb, pb, ab, gt_eval=gtb)

# Tab 3: Hiển thị KPI tóm tắt, biểu đồ trực quan và bảng tổng hợp thực nghiệm từ `results/`
with tab_bench:
    tables = summary_tables(runner.cfg, group_by="type")
    exp_res_dir = Path(runner.cfg["paths"]["results_dir"]) / runner.cfg["experiment"]
    summary_md_path = exp_res_dir / "summary.md"
    error_md_path = exp_res_dir / "error_analysis.md"
    md_sections = _parse_md_tables(summary_md_path)

    # Tìm bảng chính trong summary.md (chứa cột `method` và `context_tokens`)
    md_main_df = next(
        (df for df in md_sections.values() if {"method", "context_tokens"}.issubset(df.columns)),
        pd.DataFrame(),
    )
    md_judge_df = next(
        (df for df in md_sections.values() if {"Cặp so sánh (A vs B)", "Tiêu chí"}.issubset(df.columns)),
        pd.DataFrame(),
    )
    local_main_df = _tables_to_main_df(tables["main"])

    # Ưu tiên báo cáo chuẩn `summary.md` khi đầy đủ hơn các file `.jsonl` cục bộ (VD HotpotQA có 11 PP trong summary.md)
    prefer_summary_md = not md_main_df.empty and (len(md_main_df) >= len(local_main_df) or not md_judge_df.empty)
    source_options = []
    if not md_main_df.empty:
        source_options.append(f"Báo cáo tổng hợp đầy đủ (`summary.md` — {len(md_main_df)} phương pháp)")
    if not local_main_df.empty:
        source_options.append(f"Tính trực tiếp từ JSONL cục bộ ({len(local_main_df)} phương pháp)")

    if not source_options:
        st.info("Chưa có file kết quả trong `results/`. Hãy chạy `scripts/run_eval.py` trước.")
    else:
        default_src_idx = 0 if prefer_summary_md or md_main_df.empty else 1
        view_mode = (
            st.radio("Nguồn số liệu hiển thị:", source_options, index=default_src_idx, horizontal=True)
            if len(source_options) > 1
            else source_options[0]
        )
        use_md = "summary.md" in view_mode
        active_df = md_main_df if use_md else local_main_df

        # Hàng KPI tóm tắt nhanh
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Số phương pháp", f"{len(active_df)}")
        if "evidence_recall" in active_df.columns and active_df["evidence_recall"].notna().any():
            best_ret = active_df.loc[active_df["evidence_recall"].idxmax()]
            k2.metric("Evidence Recall cao nhất", f"{best_ret['evidence_recall']:.1f}%", delta=str(best_ret["method"]))
        elif not md_judge_df.empty:
            overall_rows = md_judge_df[md_judge_df["Tiêu chí"].str.contains("Overall", na=False)]
            if not overall_rows.empty:
                r0 = overall_rows.iloc[0]
                a_win = float(pd.to_numeric(r0["A win (%)"], errors="coerce"))
                k2.metric("Judge Overall (LightRAG)", f"{a_win:.1f}%", delta=str(r0["Cặp so sánh (A vs B)"]).replace("`", ""))
        else:
            k2.metric("Evidence Recall cao nhất", "–")

        if "f1" in active_df.columns and active_df["f1"].notna().any():
            best_f1 = active_df.loc[active_df["f1"].idxmax()]
            k3.metric("Token F1 cao nhất", f"{best_f1['f1']:.1f}%", delta=str(best_f1["method"]))
        else:
            k3.metric("Token F1 cao nhất", "N/A")

        if "retrieval_ms_p50" in active_df.columns and active_df["retrieval_ms_p50"].notna().any():
            fastest = active_df.loc[active_df["retrieval_ms_p50"].idxmin()]
            k4.metric("Truy hồi nhanh nhất (p50)", f"{fastest['retrieval_ms_p50']:.1f} ms", delta=str(fastest["method"]))
        else:
            k4.metric("Truy hồi nhanh nhất (p50)", "–")

        _render_benchmark_chart(active_df, judge_df=md_judge_df if use_md and not md_judge_df.empty else None)

        if use_md:
            st.markdown(summary_md_path.read_text(encoding="utf-8"))
        else:
            st.subheader("1. Chất lượng truy hồi & câu trả lời")
            st.markdown(to_markdown(tables["main"], ["method", "n"] + MAIN_COLS + ["context_tokens", "retrieval_ms_p50", "generation_ms_p50"]))
            st.subheader("2. Chi phí lập chỉ mục")
            st.markdown(to_markdown(tables["cost"]))
            if tables["grouped"]:
                st.subheader("3. Phân tích theo loại câu hỏi")
                st.markdown(to_markdown(tables["grouped"], ["method", "type", "n", "em", "f1", "evidence_recall", "evidence_all"]))

    if error_md_path.exists():
        with st.expander("🔍 Phân tích lỗi chi tiết (error_analysis.md)"):
            st.markdown(error_md_path.read_text(encoding="utf-8"))

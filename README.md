# TriRAG — So sánh các phương pháp truy hồi tri thức trong hệ thống hỏi đáp dựa trên RAG

> **Đề tài Nhóm 6 — Xử lý Ngôn ngữ Tự nhiên (NLP)**
> Nghiên cứu, tái lập và so sánh thực nghiệm toàn diện **11 cấu hình truy hồi** đại diện cho 4 nhóm tiếp cận RAG hiện đại trên **4 bộ dữ liệu chuẩn** (**HotpotQA**, **QASPER**, **UltraDomain**, **FB-ERQA**) cùng giao diện Demo Chatbot tiếng Việt:
> 1. **Cấu trúc phân cấp tài liệu**: **RAPTOR** (*ICLR 2024*) — `raptor` (`collapsed`), `raptor_hybrid`, `raptor_traversal`
> 2. **Kết hợp đồ thị tri thức & biểu diễn vector**: **LightRAG** (*Findings of EMNLP 2025*) — `lightrag` (`hybrid`), `lightrag_naive`, `lightrag_local`, `lightrag_global`
> 3. **Khớp cấu trúc đồ thị cho câu hỏi đa điều kiện**: **SG-RAG** (*ACL 2026*) — `sgrag` (*bridge-star subgraph matching*)
> 4. **Baselines & Cải tiến kết hợp**: **BM25**, **Dense RAG** (`BAAI/bge-m3`), **Hybrid RRF + Cross-Encoder Reranker** (`BAAI/bge-reranker-v2-m3`) và nhánh mở rộng `IRCoT`

---

## 1. Kiến trúc hệ thống & Nguyên tắc so sánh công bằng

Mọi phương pháp truy hồi đều cài đặt chung giao diện [`Retriever`](src/trirag/retrievers/base.py) và chỉ trả về **ngữ cảnh đã truy hồi** (`list[RetrievedItem]` kèm `source_doc_ids` truy vết về tài liệu gốc). Việc đóng gói ngữ cảnh theo ngân sách cố định (`context_token_budget = 2000` tokens) và gọi LLM sinh câu trả lời do [`Generator`](src/trirag/generation/generator.py) dùng chung đảm nhận:

- **Cùng mô hình embedding đa ngữ chạy local**: `BAAI/bge-m3` (`1.024` chiều, cache vector SQLite tại `.cache/`).
- **Cùng mô hình sinh & prompt**: Gemini (`gemini-3.1-flash-lite` cho sinh câu trả lời, `gemini-3.5-flash-lite` cho lập chỉ mục) đi qua [`CachedLLM`](src/trirag/llm/base.py) có cache SQLite, hỗ trợ xoay vòng nhiều API key, giới hạn tốc độ RPM (token bucket), retry/backoff tự động và bộ đếm token/lời gọi.
- **Cùng bộ độ đo**:
  - *Truy hồi (quy về ID tài liệu nguồn)*: `Evidence Recall`, `All-Evidence Recall` (đủ toàn bộ tài liệu vàng cho câu hỏi multi-hop), `Recall@k`, `MRR`, `nDCG@k`.
  - *Câu trả lời*: `Exact Match (EM)`, `Token-level F1` (theo chuẩn chính thức của HotpotQA), và `Win-rate` chấm cặp bằng `LLM-as-a-Judge` (`gemini-3-flash-preview`, đảo thứ tự A/B 2 lượt để khử thiên lệch vị trí).
  - *Chi phí & Phân tích lỗi*: Thời gian lập chỉ mục (`index_s`), số lời gọi và token LLM khi index, dung lượng đĩa (`index_mb`), độ trễ trung vị (`retrieval_ms_p50`, `generation_ms_p50`) và phân loại 4 nhóm lỗi tại [`error_sample.py`](scripts/error_sample.py).

Chi tiết kiến trúc từng mô-đun xem tại [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 2. Kết quả thực nghiệm nổi bật (Đã hoàn tất toàn bộ 4 Benchmark)

### 2.1. Thực nghiệm (A) — So sánh chung trên HotpotQA (`n = 300`, 150 `bridge` + 150 `comparison`)

| Phương pháp | EM (%) | Token F1 (%) | EvidRecall (%) | EvidAll (%) | Bridge EM / F1 | Comp EM / F1 | Retrieval p50 (ms) | Generation p50 (ms) | Index LLM Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 45.7 | 55.5 | 75.5 | 55.3 | 36.0 / 44.9 | 55.3 / 66.1 | 19.8 | 1,731.8 | 0 |
| `dense` | 57.0 | 68.7 | 91.8 | 84.3 | 46.0 / 60.1 | 68.0 / 77.2 | 400.8 | 1,549.5 | 0 |
| **`hybrid`** *(RRF + Rerank)* | **59.3** | **71.7** | **95.2** | **90.3** | **50.0 / 64.3** | **68.7 / 79.0** | 1,245.8 | **1,223.8** | 0 |
| `sgrag` | 56.7 | 69.3 | 92.8 | 87.3 | 48.0 / 63.7 | 65.3 / 74.9 | 850.2 | 5,275.9 | 0 |
| `lightrag_naive` | 56.7 | 69.1 | 91.3 | 84.0 | 48.7 / 64.1 | 64.7 / 74.1 | 7.3 | 2,757.8 | 0 *(shared)* |
| `raptor` *(collapsed)* | 57.0 | 68.8 | 93.0 | 86.3 | 47.3 / 60.7 | 66.7 / 76.9 | **1.3** | 1,757.0 | 490 |
| `lightrag` *(hybrid)* | 56.0 | 68.3 | 91.3 | 84.0 | **50.0** / 63.4 | 62.0 / 73.2 | 3,009.9 | 2,354.9 | 150 |
| `raptor_hybrid` | 54.0 | 65.9 | 91.7 | 83.3 | 44.0 / 56.9 | 64.0 / 75.0 | 22.9 | 1,288.9 | 0 *(shared)* |
| `lightrag_local` | 53.7 | 65.9 | 87.7 | 78.0 | 46.0 / 59.9 | 61.3 / 71.9 | 225.1 | 3,420.7 | 0 *(shared)* |
| `lightrag_global` | 31.7 | 36.8 | 49.0 | 35.0 | 41.3 / 49.3 | 22.0 / 24.4 | 236.7 | 2,763.4 | 0 *(shared)* |
| `raptor_traversal` | 15.7 | 18.4 | 37.2 | 23.7 | 10.7 / 13.5 | 20.7 / 23.4 | 2.2 | 1,739.1 | 0 *(shared)* |

### 2.2. Thực nghiệm (B1–B3) — Tái lập trên dữ liệu đặc thù từng bài báo

| Thực nghiệm | Bộ dữ liệu | Kết quả chính nổi bật | Báo cáo chi tiết |
|---|---|---|---|
| **(B1) RAPTOR** | **QASPER** (`n = 50`, 15 bài báo dài) | `raptor_traversal` đạt đỉnh **59.8% EvidRecall / 50.0% EvidAll / 46.9% MRR**; `raptor` đạt **58.7% / 48.0%** (vượt `dense` `51.5%`, `hybrid` `50.6%`, `bm25` `33.2%`). | [results/repro_raptor_qasper/summary.md](results/repro_raptor_qasper/summary.md) |
| **(B2) LightRAG** | **UltraDomain** (`n = 40`, ~150k tok) | `lightrag` (`hybrid`) thắng **`dense`** **53.2% vs 46.8%** (`Overall`) và thắng **`lightrag_naive`** **53.4% vs 46.6%** qua `LLM-as-a-Judge` (`gemini-3-flash-preview`). | [results/repro_lightrag_ud/summary.md](results/repro_lightrag_ud/summary.md) |
| **(B3) SG-RAG** | **FB-ERQA** (`n = 300`, 400 `.graphml`) | `sgrag` đạt **87.7% EM / 88.4% F1 / 95.3% EvidRecall / 88.9% MRR** (vượt `bm25` `86.7%` EvidRecall), **0** lượt LLM lúc index. | [results/repro_sgrag_erqa/summary.md](results/repro_sgrag_erqa/summary.md) |

- **Điểm rút ra cốt lõi**: `hybrid` (BM25 + Dense + Cross-Encoder) tối ưu nhất trên kho văn bản ngắn rời rạc (`71.7%` F1 trên HotpotQA); `raptor` nổi bật về tốc độ trực tuyến (`1.3 ms`) và bao phủ trên tài liệu dài đơn lẻ (QASPER `59.8%` EvidRecall); `lightrag` trội ở tổng hợp khái quát (UltraDomain) và nối bước `bridge` (`50.0%` EM); `sgrag` đạt hiệu năng vượt trội trên truy vấn đa điều kiện có đồ thị (`88.4%` F1 trên FB-ERQA) và đứng #2 F1 (`69.3%`) trên HotpotQA với **0 lượt gọi LLM khi index**.
- Xem phân tích đầy đủ và trực quan hóa bằng biểu đồ tại [docs/BENCHMARKS.md](docs/BENCHMARKS.md) và [`notebooks/TriRAG_Benchmarks_Visualization.ipynb`](notebooks/TriRAG_Benchmarks_Visualization.ipynb).

---

## 3. Thư mục Tài liệu (`docs/` & `notebooks/`)

| Tài liệu | Nội dung chính |
|---|---|
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Tổng hợp toàn bộ số liệu End-to-End, phân tích lỗi & khuyến nghị lựa chọn phương pháp |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Kiến trúc hệ thống, cơ chế cache/multi-key/resume, CLI pipeline & thiết kế Streamlit UI |
| [docs/BASELINES.md](docs/BASELINES.md) | Phân tích chi tiết `BM25`, `Dense`, `Hybrid BGE`, bảng metric `@2/@5/@10` và mở rộng `IRCoT` |
| [docs/RAPTOR.md](docs/RAPTOR.md) | Nguyên lý, cải tiến `_SafeClustering`, `raptor_hybrid` & phân tích thực nghiệm QASPER / HotpotQA |
| [docs/LIGHTRAG.md](docs/LIGHTRAG.md) | Nguyên lý KG hai cấp, 4 chế độ ablation, kết quả HotpotQA End-to-End & UltraDomain LLM-Judge |
| [docs/SGRAG.md](docs/SGRAG.md) | Thuật toán khớp đồ thị con sao-cầu 3 nguồn, phân rã ràng buộc & kết quả FB-ERQA / HotpotQA |
| [TriRAG_Benchmarks_Visualization.ipynb](notebooks/TriRAG_Benchmarks_Visualization.ipynb) | Notebook trực quan hóa toàn bộ 4 bộ benchmark bằng `matplotlib` |
| [RAPTOR_Colab_T4.ipynb](notebooks/RAPTOR_Colab_T4.ipynb) | Notebook chạy thực nghiệm RAPTOR trên Google Colab GPU T4 + Google Drive |

---

## 4. Cấu trúc thư mục & Minh bạch phần kế thừa / tự thực hiện

```text
TriRAG/
├── configs/                        # 6 cấu hình YAML cho từng thực nghiệm
│   ├── hotpot_common.yaml          # (A) So sánh chung 11 phương pháp trên HotpotQA (300 câu)
│   ├── hotpot_baseline.yaml        # (A') Đánh giá 3 baseline mặc định (bm25, dense, hybrid)
│   ├── repro_raptor_qasper.yaml    # (B1) Tái lập RAPTOR trên QASPER (15 bài báo, 50 câu)
│   ├── repro_lightrag_ud.yaml      # (B2) Tái lập LightRAG trên UltraDomain (40 câu + LLM Judge)
│   ├── repro_sgrag_erqa.yaml       # (B3) Tái lập SG-RAG trên FB-ERQA (300 câu, 400 .graphml)
│   └── demo_vi.yaml                # (C) Demo hỏi đáp đề cương môn học tiếng Việt
├── docs/                           # Báo cáo kỹ thuật, phân tích lỗi & PDF bài báo gốc
├── notebooks/                      # Notebook trực quan hóa benchmark & Colab runner
├── results/                        # Kết quả JSONL, summary.md, summary.tex & error_analysis.md
├── src/trirag/                     # [NHÓM TỰ XÂY DỰNG]
│   ├── llm/                        # Client Gemini + OpenAI-compat, cache SQLite, rate limiter, usage tracker
│   ├── embeddings.py               # SentenceTransformer (bge-m3) có cache vector + HashEmbedder cho test
│   ├── data/                       # Schema, chunking, loaders: HotpotQA, QASPER, UltraDomain, ERQA, vi_docs
│   ├── retrievers/                 # Giao diện Retriever + BM25, Dense, Hybrid(+Rerank), IRCoT, RAPTOR/LightRAG/SG-RAG
│   ├── generation/                 # Đóng gói ngữ cảnh theo ngân sách token + prompt chuẩn + Generator
│   └── eval/                       # Độ đo EM/F1/Recall/MRR/nDCG, LLM-judge đảo vị trí, ExperimentRunner, summary
├── scripts/                        # [NHÓM TỰ XÂY DỰNG] prepare_data, build_index, run_eval, make_tables, error_sample
├── app/
│   └── streamlit_app.py            # [NHÓM TỰ XÂY DỰNG] Giao diện Chatbot 3 tab kèm trích dẫn & bảng benchmark
├── tests/                          # [NHÓM TỰ XÂY DỰNG] 36 unit & smoke test cho toàn bộ pipeline
└── third_party/                    # [KẾ THỪA MÃ NGUỒN TÁC GIẢ — git submodule]
    ├── raptor/                     # parthsarthi03/raptor (commit 7da1d48)
    └── SG-RAG/                     # CAU-X-AI-Lab/SG-RAG (commit 49bad56, kèm FB-ERQA trong SG-RAG-EXAMPLES/)
```

| Thành phần | Nguồn kế thừa | Phần nhóm tự xây dựng / điều chỉnh |
|---|---|---|
| **RAPTOR** | `third_party/raptor` (`7da1d48`) | [`raptor_adapter.py`](src/trirag/retrievers/raptor_adapter.py), [`qasper.py`](src/trirag/data/qasper.py), [docs/RAPTOR.md](docs/RAPTOR.md): nạp nhẹ không kéo `T5`/không treo offline `tiktoken`, nối `CachedLLM` & Embedder dùng chung, `_SafeClustering` chặn đệ quy vô tận UMAP/GMM, chia sẻ cây `share_index_from`, `raptor_hybrid` (RRF + neo nút lá), và loader QASPER hỗ trợ `figures_and_tables` (`FLOAT SELECTED:`). |
| **LightRAG** | `lightrag-hku` | [`lightrag_adapter.py`](src/trirag/retrievers/lightrag_adapter.py), [docs/LIGHTRAG.md](docs/LIGHTRAG.md): bọc async `CachedLLM` & `bge-m3`, dùng `query_data()` để tách ngữ cảnh (`chunks` + `relationships` + `entities`) kèm `file_path` nguồn và `share_index_from` giữa 4 chế độ `hybrid`/`local`/`global`/`naive`. |
| **SG-RAG & ERQA** | `third_party/SG-RAG` (`49bad56`, `SG-RAG-EXAMPLES/`) | [`erqa.py`](src/trirag/data/erqa.py), [`sgrag_lite.py`](src/trirag/retrievers/sgrag_lite.py), [docs/SGRAG.md](docs/SGRAG.md): đọc 2.003 đồ thị `.graphml` FB-ERQA, cài đặt thuật toán phân rã ràng buộc câu hỏi + biểu diễn nút trội + khớp đồ thị con sao-cầu (*bridge-star subgraph matching*) chạy được trên cả ERQA và văn bản phẳng. |
| **Baselines, Eval, Demo** | — | Toàn bộ `bm25.py`, `dense.py`, `hybrid.py` (RRF + `bge-reranker-v2-m3`), `ircot.py`, `eval/`, `scripts/`, `app/streamlit_app.py`, `tests/`. |

---

## 5. Cài đặt môi trường & Kiểm thử

```bash
# 1. Cài đặt dependencies vào môi trường Python 3.11 (.venv)
~/.local/bin/uv sync --extra all --group dev

# 2. Cấu hình khoá API (mỗi thành viên dùng API key của chính mình)
cp .env.example .env
# Điền GEMINI_API_KEY=... (hỗ trợ xoay vòng GEMINI_API_KEY_1..N và JUDGE_API_KEY riêng nếu cần)

# 3. Chạy 36 unit & smoke test tự động (chạy offline, 0 tốn quota API)
.venv/bin/pytest tests/ -v
```

---

## 6. Hướng dẫn tái lập các thực nghiệm & Chạy Demo

### Thực nghiệm (A) — So sánh chung trên HotpotQA (300 câu, 11 phương pháp)

```bash
# Bước 1: Tải HotpotQA dev (distractor) và lấy mẫu 300 câu cố định theo seed=42
.venv/bin/python scripts/prepare_data.py --config configs/hotpot_common.yaml

# Bước 2: Chạy nhanh 3 baseline (chỉ truy hồi, 0 tốn API) hoặc chạy thử 20 câu đầu
.venv/bin/python scripts/run_eval.py --config configs/hotpot_baseline.yaml --methods bm25,dense,hybrid --retrieval-only

# Bước 3: Chạy đầy đủ 11 phương pháp (hỗ trợ tạm dừng và resume theo QID)
.venv/bin/python scripts/run_eval.py --config configs/hotpot_common.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal,raptor_hybrid,lightrag,lightrag_local,lightrag_global,lightrag_naive,sgrag

# Bước 4: Xuất bảng Markdown + LaTeX (kèm phân tích bridge vs comparison) và phân tích lỗi
.venv/bin/python scripts/make_tables.py --config configs/hotpot_common.yaml --group-by type
.venv/bin/python scripts/error_sample.py --config configs/hotpot_common.yaml
```

### Thực nghiệm (B) — Tái lập thu nhỏ trên dữ liệu gốc của từng bài báo

```bash
# (B1) RAPTOR trên QASPER (15 bài báo khoa học, 50 câu hỏi; chi tiết tại docs/RAPTOR.md)
.venv/bin/python scripts/prepare_data.py --config configs/repro_raptor_qasper.yaml
.venv/bin/python scripts/run_eval.py --config configs/repro_raptor_qasper.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal,raptor_hybrid
.venv/bin/python scripts/make_tables.py --config configs/repro_raptor_qasper.yaml

# (B2) LightRAG trên UltraDomain + chấm cặp Win-rate bằng LLM-as-a-Judge (chi tiết tại docs/LIGHTRAG.md)
.venv/bin/python scripts/prepare_data.py --config configs/repro_lightrag_ud.yaml
.venv/bin/python scripts/run_eval.py --config configs/repro_lightrag_ud.yaml --methods dense,lightrag,lightrag_naive --judge-pair lightrag,dense
.venv/bin/python scripts/run_eval.py --config configs/repro_lightrag_ud.yaml --methods lightrag,lightrag_naive --judge-pair lightrag,lightrag_naive
.venv/bin/python scripts/make_tables.py --config configs/repro_lightrag_ud.yaml

# (B3) SG-RAG trên FB-ERQA (đọc trực tiếp từ third_party/SG-RAG/SG-RAG-EXAMPLES; chi tiết tại docs/SGRAG.md)
.venv/bin/python scripts/prepare_data.py --config configs/repro_sgrag_erqa.yaml
.venv/bin/python scripts/run_eval.py --config configs/repro_sgrag_erqa.yaml --methods bm25 --retrieval-only
.venv/bin/python scripts/run_eval.py --config configs/repro_sgrag_erqa.yaml --methods sgrag
.venv/bin/python scripts/make_tables.py --config configs/repro_sgrag_erqa.yaml
```

### Thực nghiệm (C) & Giao diện Demo Chatbot Streamlit ([`app/streamlit_app.py`](app/streamlit_app.py))

1. Đặt thêm tài liệu PDF/MD/TXT vào `data/raw/vi_docs/` (hoặc tải trực tiếp từ thanh bên trong ứng dụng; kho mặc định đã có [`de_cuong_hoc_phan_nlp_cntt.md`](data/raw/vi_docs/de_cuong_hoc_phan_nlp_cntt.md), `1. Giới thiệu môn học.pdf` và [`vi_questions.jsonl`](data/raw/vi_questions.jsonl)).
2. Tiền xử lý và khởi chạy giao diện 3 tab (*Hỏi đáp & Trích dẫn nguồn*, *So sánh trực tiếp 2 phương pháp*, *Bảng kết quả thực nghiệm*):

```bash
.venv/bin/python scripts/prepare_data.py --config configs/demo_vi.yaml
.venv/bin/streamlit run app/streamlit_app.py
```

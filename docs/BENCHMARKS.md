# Báo cáo Tổng hợp Thực nghiệm & Đối chiếu Toàn diện (`TriRAG Benchmarks`)

> Tài liệu tổng hợp toàn bộ kết quả thực nghiệm chính thức của Nhóm 6 trên **4 bộ dữ liệu** (**HotpotQA**, **QASPER**, **UltraDomain**, **FB-ERQA**) sau khi hoàn tất cả pha Retrieval và End-to-End Generation cho **11 cấu hình truy hồi**. Dữ liệu được kiểm chứng khớp 100% với các bảng trong [`results/`](../results) và được trực quan hóa tại [`notebooks/TriRAG_Benchmarks_Visualization.ipynb`](../notebooks/TriRAG_Benchmarks_Visualization.ipynb).

---

## 1. Giao thức đánh giá thống nhất

| Thực nghiệm | Bộ dữ liệu | Quy mô kho & câu hỏi | Phương pháp đánh giá | Model `index_llm` / `llm` / `judge` | Budget & Prompt |
|---|---|---|---|---|---|
| **(A) `hotpot_common`** | HotpotQA `dev` (`distractor`) | **300** câu (`150 bridge` + `150 comparison`), **2.956** đoạn Wikipedia | **11 phương pháp** (`bm25`, `dense`, `hybrid`, 4×`lightrag`, 3×`raptor`, `sgrag`) | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / – | `2.000` tok · `qa_short` (`64` tok) |
| **(B1) `repro_raptor_qasper`** | QASPER `dev` v0.3 | **50** câu trên **15** bài báo khoa học (**876** đoạn) | **6 phương pháp** (`bm25`, `dense`, `hybrid`, `raptor`, `raptor_hybrid`, `raptor_traversal`) | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / – | `2.000` tok · `qa_paragraph` (`128` tok) |
| **(B2) `repro_lightrag_ud`** | UltraDomain `cs.jsonl` | **40** câu (`2×4×5`), **121** đoạn (~150k tokens) | **3 phương pháp** (`dense`, `lightrag`, `lightrag_naive`) + 2 cặp Judge | `gemini-3.1-flash-lite` / `gemini-3.1-flash-lite` / `gemini-3-flash-preview` | `2.000` tok · `qa_long` (`512` tok) |
| **(B3) `repro_sgrag_erqa`** | FB-ERQA (`third_party/SG-RAG`) | **300** câu đa điều kiện, **400** đồ thị con `.graphml` | **2 phương pháp** (`bm25` retrieval-only, `sgrag` full) | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` / – | `2.000` tok · `qa_short` (`64` tok) |

- **Embedding dùng chung**: `BAAI/bge-m3` (`1.024` chiều, `max_seq_length = 512`, cache vector SQLite).
- **Reranker dùng chung cho `hybrid` / `raptor_hybrid` (trên QASPER)**: `BAAI/bge-reranker-v2-m3`.
- **Phân loại lỗi 4 nhóm** cho mọi câu trả lời sai (`EM = 0` và `F1 < 0.5`, tính bởi [`scripts/error_sample.py`](../scripts/error_sample.py)):
  1. `missing_evidence`: Không truy hồi được tài liệu nào (`context_doc_ids` rỗng).
  2. `constraint_or_hop_omission`: Thiếu ít nhất 1 tài liệu vàng ($0 < \text{evidence\_recall} < 1$).
  3. `wrong_distractor`: Ngữ cảnh khác rỗng nhưng không chứa tài liệu vàng nào ($\text{evidence\_recall} = 0$).
  4. `generation_or_hallucination`: Truy hồi đã đủ toàn bộ tài liệu vàng ($\text{evidence\_all} = 1$) nhưng LLM sinh đáp án sai.

---

## 2. Thực nghiệm (A) — HotpotQA (`n = 300`, 11 phương pháp)

Nguồn gốc: [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md), [`results/hotpot_common/summary.tex`](../results/hotpot_common/summary.tex), [`results/hotpot_common/error_analysis.md`](../results/hotpot_common/error_analysis.md).

### 2.1. Bảng tổng hợp chất lượng End-to-End, độ trễ & chi phí lập chỉ mục

| method | EM | F1 | EvidRec | EvidAll | R@5 | AllR@5 | MRR | nDCG@10 | Ctx Tok | Ret p50 (ms) | Gen p50 (ms) | Index (s) | Index LLM Calls | Index MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 45.7 | 55.5 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 1,731.8 | 0.5 | 0 | 4.0 |
| `dense` | 57.0 | 68.7 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 1,549.5 | 4,159.9 | 0 | 14.0 |
| **`hybrid`** | **59.3** | **71.7** | **95.2** | **90.3** | **95.2** | **90.3** | **98.8** | **95.2** | 624.5 | 1,245.8 | **1,223.8** | 0.5 | 0 | 17.9 |
| `lightrag` | 56.0 | 68.3 | 91.3 | 84.0 | 87.5 | 77.0 | 94.7 | 86.9 | 1,978.9 | 3,009.9 | 2,354.9 | 617.2 | 150 | 408.6 |
| `lightrag_naive` | 56.7 | 69.1 | 91.3 | 84.0 | 88.3 | 78.7 | 95.0 | 88.7 | 1,374.4 | 7.3 | 2,757.8 | 3.7 | 0 | 0.0 |
| `lightrag_local` | 53.7 | 65.9 | 87.7 | 78.0 | 85.2 | 73.3 | 94.3 | 85.8 | 1,972.3 | 225.1 | 3,420.7 | 3.4 | 0 | 0.0 |
| `lightrag_global` | 31.7 | 36.8 | 49.0 | 35.0 | 46.7 | 30.7 | 59.9 | 48.6 | 1,982.2 | 236.7 | 2,763.4 | 3.9 | 0 | 0.0 |
| `raptor` | 57.0 | 68.8 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | **1.3** | 1,757.0 | 2,361.3 | 490 | 35.6 |
| `raptor_hybrid` | 54.0 | 65.9 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 1,288.9 | 0.4 | 0 | 0.0 |
| `raptor_traversal` | 15.7 | 18.4 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 1,739.1 | 14.9 | 0 | 0.0 |
| `sgrag` | 56.7 | 69.3 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 | 5,275.9 | 3,432.2 | 0 | 127.1 |

*(Ghi chú token LLM khi index: `lightrag` dùng `280,729` in / `84,407` out tokens; `raptor` dùng `477,500` in / `72,171` out tokens. Các biến thể có `share_index_from` dùng lại chỉ mục đã dựng với `0` lượt LLM thêm.)*

### 2.2. Phân tách theo dạng suy luận (`bridge` vs `comparison`) & Phân bố lỗi (`F1 < 0.5`)

| method | Bridge EM / F1 | Bridge EvidRec / EvidAll | Comp EM / F1 | Comp EvidRec / EvidAll | `n_wrong` (`F1 < 0.5`) | `hop_omission` | `wrong_distractor` | `gen_or_halluc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 36.0 / 44.9 | 70.3 / 46.0 | 55.3 / 66.1 | 80.7 / 64.7 | 127 | 80 (63.0%) | 12 (9.4%) | 35 (27.6%) |
| `dense` | 46.0 / 60.1 | 84.7 / 70.7 | 68.0 / 77.2 | 99.0 / 98.0 | 86 | 33 (38.4%) | 2 (2.3%) | 51 (59.3%) |
| **`hybrid`** | **50.0 / 64.3** | **90.3 / 80.7** | **68.7 / 79.0** | **100.0 / 100.0** | **76** | **21 (27.6%)** | **0 (0.0%)** | 55 (72.4%) |
| `lightrag` | **50.0** / 63.4 | 86.3 / 75.3 | 62.0 / 73.2 | 96.3 / 92.7 | 86 | 25 (29.1%) | 4 (4.7%) | 57 (66.3%) |
| `lightrag_naive` | 48.7 / 64.1 | 84.3 / 71.3 | 64.7 / 74.1 | 98.3 / 96.7 | 82 | 20 (24.4%) | 4 (4.9%) | 58 (70.7%) |
| `lightrag_local` | 46.0 / 59.9 | 79.0 / 63.3 | 61.3 / 71.9 | 96.3 / 92.7 | 94 | 35 (37.2%) | 8 (8.5%) | 51 (54.3%) |
| `lightrag_global` | 41.3 / 49.3 | 65.0 / 52.0 | 22.0 / 24.4 | 33.0 / 18.0 | 185 | 55 (29.7%) | 110 (59.5%) | 20 (10.8%) |
| `raptor` | 47.3 / 60.7 | 87.7 / 76.0 | 66.7 / 76.9 | 98.3 / 96.7 | 85 | 27 (31.8%) | 1 (1.2%) | 57 (67.1%) |
| `raptor_hybrid` | 44.0 / 56.9 | 85.7 / 71.3 | 64.0 / 75.0 | 97.7 / 95.3 | 95 | 34 (35.8%) | **0 (0.0%)** | 61 (64.2%) |
| `raptor_traversal` | 10.7 / 13.5 | 33.3 / 22.0 | 20.7 / 23.4 | 41.0 / 25.3 | 242 | 68 (28.1%) | 145 (59.9%) | 29 (12.0%) |
| `sgrag` | 48.0 / 63.7 | 88.0 / 77.3 | 65.3 / 74.9 | 97.7 / 97.3 | 82 | 21 (25.6%) | 5 (6.1%) | 56 (68.3%) |

**Điểm nhấn trên HotpotQA:**
- **Hạng 1 toàn bảng**: `hybrid` (BM25 + Dense `bge-m3` + `bge-reranker-v2-m3`) dẫn đầu ở mọi độ đo chất lượng (**59.3% EM**, **71.7% F1**, **95.2% EvidRec**, **90.3% EvidAll**, **0%** `wrong_distractor`).
- **Top 2 & Top 3 cận sát**: `sgrag` (**69.3% F1**, **87.3% EvidAll**, `n_wrong = 82`, 0 LLM index) và `raptor` (**57.0% EM**, **68.8% F1**, **93.0% EvidRec**, nhanh nhất hệ thống với **1.3 ms** retrieval p50), kế đến là `lightrag_naive` (**56.7% EM**, **69.1% F1**, `7.3 ms`, `n_wrong = 82`).
- **Sức mạnh `bridge` vs `comparison`**: Trên câu bắc cầu `bridge`, `hybrid` và `lightrag` (`hybrid`) đồng dẫn đầu **50.0% EM**; tuy nhiên trên `comparison`, các phương pháp bơm nhiều ngữ cảnh tóm tắt/đồ thị phụ (`lightrag`, `sgrag`) bị loãng nhẹ hơn so với truy hồi chunk gọn (`hybrid` 79.0%, `dense` 77.2%, `raptor` 76.9%).
- **Ablation cảnh báo**: Hai biến thể duyệt tham lam/toàn cục đơn thuần trên kho Wikipedia rời rạc đều sụp đổ mạnh (`raptor_traversal` `18.4% F1` với `145` lỗi `wrong_distractor`; `lightrag_global` `36.8% F1` với `110` lỗi `wrong_distractor`).

---

## 3. Thực nghiệm (B1–B3) — Tái lập theo bài báo gốc

### 3.1. (B1) QASPER (`n = 50`, 15 bài báo khoa học dài)
Nguồn: [`results/repro_raptor_qasper/summary.md`](../results/repro_raptor_qasper/summary.md) & [`error_analysis.md`](../results/repro_raptor_qasper/error_analysis.md).

| method | EM | F1 | EvidRec | EvidAll | MRR | nDCG@10 | Ret p50 (ms) | Index (s / LLM / MB) | `F1 < 0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `bm25` | 4.0 | 22.0 | 33.2 | 28.0 | 24.1 | 27.7 | **0.5** | 1.0s / 0 / 1.3 | 43 |
| **`dense`** | **4.0** | **29.9** | 51.5 | 42.0 | 41.5 | **45.5** | 0.8 | 79.8s / 0 / 4.6 | **37** |
| `hybrid` | **4.0** | 28.8 | 50.6 | 42.0 | 46.0 | **45.5** | 43,475.4 | 2.3s / 0 / 5.9 | **37** |
| `raptor` | **4.0** | 28.0 | 58.7 | 48.0 | 44.8 | 44.8 | 1.9 | 1,023.6s / 224 / 12.6 | 38 |
| `raptor_hybrid` | 2.0 | 27.0 | 51.3 | 44.0 | 39.2 | 38.7 | 2.1 | 0.4s / 0 / 0.0 | 40 |
| **`raptor_traversal`** | 2.0 | 27.0 | **59.8** | **50.0** | **46.9** | 43.7 | 1.1 | 0.4s / 0 / 0.0 | 39 |

- **Kết luận QASPER**: Trên **tài liệu khoa học dài đơn lẻ**, cấu trúc cây phân cấp của RAPTOR (`raptor_traversal` **59.8%** EvidRec / **50.0%** EvidAll; `raptor` **58.7% / 48.0%**) vượt trội hoàn toàn cả `bm25` (`33.2%`), `dense` (`51.5%`) và `hybrid` (`50.6%`) về độ phủ bằng chứng (giảm `wrong_distractor` từ `29` ở BM25 xuống `13`).

### 3.2. (B2) UltraDomain (`n = 40`, ~150k tokens) & LLM-as-a-Judge (`gemini-3-flash-preview`)
Nguồn: [`results/repro_lightrag_ud/summary.md`](../results/repro_lightrag_ud/summary.md) & các file `judge_*.json`.

| method | Ret p50 (ms) | Gen p50 (ms) | Ctx Tok | Index (s / LLM / MB) | Judge `lightrag vs dense` *(Overall)* | Judge `lightrag vs lightrag_naive` *(Overall)* |
|---|---:|---:|---:|---|---|---|
| `dense` | 17.9 | 5,485.1 | 2,000.0 | 13.6s / 0 / 1.1 | 46.8% | – |
| **`lightrag`** *(hybrid)* | 1,118.0 | **1,845.1** | 1,992.2 | 679.7s / 278 / 24.7 | **53.2%** *(Comprehensiveness 53.2%, Diversity 55.1%)* | **53.4%** |
| `lightrag_naive` | **12.8** | 3,451.7 | 1,983.3 | 0.1s / 0 / 0.0 | – | 46.6% |

- **Kết luận UltraDomain**: Trên các câu hỏi tổng hợp mức khái quát trải rộng 150k token, đồ thị thực thể-quan hệ của `lightrag` (`hybrid`) thắng cả `dense` (**53.2% vs 46.8%**) lẫn biến thể phẳng `lightrag_naive` (**53.4% vs 46.6%**) ở tiêu chí tổng thể `Overall`.

### 3.3. (B3) FB-ERQA (`n = 300`, 400 đồ thị con `.graphml`)
Nguồn: [`results/repro_sgrag_erqa/summary.md`](../results/repro_sgrag_erqa/summary.md) & [`error_analysis.md`](../results/repro_sgrag_erqa/error_analysis.md).

| method | EM | F1 | EvidRec | EvidAll | MRR | nDCG@10 | Ret p50 (ms) | Gen p50 (ms) | Index (s / LLM / MB) | `F1 < 0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `bm25` *(retrieval-only)* | – | – | 86.7 | 86.7 | 79.3 | 83.1 | **0.9** | – | 0.0s / 0 / 1.6 | – |
| **`sgrag`** *(full)* | **87.7** | **88.4** | **95.3** | **95.3** | **88.9** | **91.2** | 80.4 | 6,242.2 | 680.4s / **0** / 10.8 | 35 *(14 distractor, 21 gen)* |

---

## 4. Ma trận tổng hợp & Khuyến nghị lựa chọn kiến trúc RAG

| Bài toán / Đặc trưng dữ liệu | Phương pháp khuyến nghị hàng đầu | Phương pháp thay thế tốt | Lý do từ thực nghiệm TriRAG |
|---|---|---|---|
| **Kho văn bản ngắn, thực thể rời rạc**, cần `EM`/`F1` cao nhất | **`hybrid`** *(BM25 + Dense `bge-m3` + `bge-reranker-v2-m3`)* | `sgrag` / `raptor` | Đạt #1 mọi độ đo trên HotpotQA (`59.3% EM / 71.7% F1`, `90.3% EvidAll`), `0` LLM call lúc index, `0` lỗi `wrong_distractor`. |
| **Tài liệu dài đơn lẻ có cấu trúc mục rõ ràng** (bài báo, giáo trình, báo cáo) | **`raptor`** *(collapsed hoặc traversal theo cấu trúc bài)* | `dense` (`bge-m3`) | Đạt đỉnh bao phủ bằng chứng trên QASPER (**58.7–59.8% EvidRec**), truy hồi trực tuyến siêu nhanh (**1.1–1.9 ms**). |
| **Hệ thống cần truy hồi real-time (1–10 ms)** không muốn rerank nặng | **`raptor`** *(collapsed)* hoặc **`lightrag_naive`** | `bm25` *(nếu 0 GPU)* | `raptor` đạt `1.3 ms` (`68.8% F1`); `lightrag_naive` đạt `7.3 ms` (`69.1% F1`) — nhanh hơn `hybrid` 170–950 lần. |
| **Tổng hợp khái quát đa chiều** trên kho lớn (*sensemaking*) | **`lightrag`** *(hybrid)* | `lightrag_naive` | Thắng `dense` (**53.2%**) và `naive` (**53.4%**) ở `Overall` trên UltraDomain nhờ đồ thị quan hệ đa mức. |
| **Truy vấn đa điều kiện / có sẵn Knowledge Graph hoặc cần 0 LLM index** | **`sgrag`** *(bridge-star subgraph)* | `hybrid` | Đạt **87.7% EM / 88.4% F1** trên FB-ERQA và #2 **69.3% F1** trên HotpotQA với **0 lượt LLM index**. |

**Xem chi tiết từng nhánh:** [BASELINES.md](BASELINES.md) · [RAPTOR.md](RAPTOR.md) · [LIGHTRAG.md](LIGHTRAG.md) · [SGRAG.md](SGRAG.md) · [ARCHITECTURE.md](ARCHITECTURE.md).

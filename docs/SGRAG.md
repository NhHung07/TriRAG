# SG-RAG — Khớp đồ thị con sao-cầu cho câu hỏi đa điều kiện

> **Hướng 3: SG-RAG** (*Structure Guided Retrieval-Augmented Generation*, ACL 2026) trong hệ thống `TriRAG` — chuyên biệt cho truy vấn nhiều ràng buộc trên đồ thị tri thức (FB-ERQA) và suy luận đa bước trên văn bản phẳng (HotpotQA).

---

## 1. Tổng quan phương pháp & Luồng xử lý trong `TriRAG`

Trong RAG truyền thống hoặc tìm kiếm vector thông thường, câu hỏi chứa **nhiều ràng buộc đồng thời** (VD: *"nhà soạn nhạc giành giải X, được đề cử cho phim Y, gắn với thể loại phiêu lưu ở Mỹ"*) dễ bị kéo về các tài liệu chỉ khớp mạnh **1–2 điều kiện nổi bật** thay vì giao hội của tất cả ràng buộc. SG-RAG giải quyết vấn đề này bằng mô hình hóa **đồ thị con dạng sao-cầu (*bridge-star subgraph*)**, được hiện thực hóa qua [`SGRAGLiteRetriever`](../src/trirag/retrievers/sgrag_lite.py) và [`SGRAGRetriever`](../src/trirag/retrievers/sgrag_lite.py) theo 4 bước:

1. **Xây dựng đồ thị tri thức 3 nguồn (0 lượt gọi LLM bắt buộc)**:
   - **Nguồn 1 — Triples có sẵn (`doc.meta["triples"]`)**: Đọc trực tiếp từ 2.003 đồ thị Freebase `.graphml` của bộ **FB-ERQA** thông qua [`parse_graphml_file()`](../src/trirag/data/erqa.py).
   - **Nguồn 2 — Tái sử dụng đồ thị LightRAG (`_try_load_lightrag_graph`)**: Nếu cùng kho đã dựng `graph_chunk_entity_relation.graphml` ở `indexes/<exp>/lightrag/`, tự động nạp làm xương sống quan hệ bổ sung.
   - **Nguồn 3 — Trích xuất trên văn bản phẳng (`_build_text_triples`)**: Trên HotpotQA, QASPER hoặc tài liệu tiếng Việt, dùng `extract_entities_from_text()` (cụm viết hoa hỗ trợ tiếng Việt, cụm trong ngoặc kép, mẫu năm–sự kiện) và tiêu đề tài liệu để tạo các cạnh `mentioned_with` và `co_occurs` theo từng câu mà **không tốn lượt gọi LLM khi index**.
2. **Phân rã ràng buộc & gợi ý loại thực thể đích (`extract_query_constraints`)**:
   - Mở rộng các cấu trúc năm phối hợp (VD: `"2000, 2012, and 1984 Summer Olympics"` $\rightarrow$ 3 ràng buộc độc lập) và trích danh sách thực thể mỏ neo $C = \{c_1, \dots, c_m\}$.
   - Trích từ khóa loại thực thể đích từ đầu câu hỏi qua `_TARGET_HINTS` (`sport`, `event`, `award`, `film`, `institution`, `university`, `country`, `city`, `person`, `organization`).
3. **Biểu diễn nút trội & neo thực thể (`_match_anchors`)**:
   - Mã hóa mỗi nút KG dưới dạng *dominant neighborhood representation*: `"<nhãn> (<các từ khóa quan hệ lân cận>)"` bằng `Embedder` dùng chung (`BAAI/bge-m3`).
   - Cho điểm mỗi cặp `(ràng buộc, nút)` theo thứ tự ưu tiên: khớp chính xác (`1.0`) $>$ chuỗi con (`0.92`) $>$ khớp nguyên từ trong câu hỏi (`0.95`) $>$ cosine similarity ($\ge 0.45$, nhân hệ số `0.85`).
4. **Khớp đồ thị con sao-cầu & xếp hạng tài liệu (`_retrieve`)**:
   - Với từng nhóm mỏ neo, duyệt các nút hàng xóm lân cận `1–2` bước nhảy (loại trừ tự nối giữa các mỏ neo khi có $\ge 2$ ràng buộc) để chấm điểm ứng viên tâm sao $u^*$ theo:
     $$\text{ưu tiên}(u^*) = \bigl(\text{số ràng buộc thỏa mãn},\ \text{tổng điểm khớp + } 0.35 \times \text{target\_hint\_overlap}\bigr)$$
   - Phát hành tối đa `max_star_subgraphs = 5` ngữ cảnh đường đi đồ thị (`kind="path"`, nêu rõ thực thể ứng viên và các cạnh thỏa mãn ràng buộc) **kèm** `top_k` đoạn tài liệu xếp hạng kết hợp:
     $$\text{score}(d) = \text{dense\_sim}(d, q) + 1.5 \times \text{doc\_graph\_votes}(d)$$
   - Do đặt `chunk_ranked = False`, `Generator` nhận đồng thời cả cấu trúc đường đi (`path`) và các đoạn gốc (`chunk`) trong ngân sách `2.000` tokens.

---

## 2. Minh bạch mã nguồn kế thừa vs. phần tự viết / chỉnh sửa

| Thành phần | Nguồn kế thừa | Phần tự viết hoặc chỉnh sửa |
|---|---|---|
| Dữ liệu chuẩn FB-ERQA & paper gốc | [`third_party/SG-RAG`](../third_party/SG-RAG) (`CAU-X-AI-Lab/SG-RAG`, commit `49bad56`, `SG-RAG-EXAMPLES/` gồm 2.003 đồ thị `.graphml` và CSV câu hỏi) & [`SG-RAG.pdf`](SG-RAG.pdf) | — |
| Loader bộ dữ liệu FB-ERQA | — | [`src/trirag/data/erqa.py`](../src/trirag/data/erqa.py): `parse_graphml_file()` trích bộ 4 `(head, rel, desc, tail)` làm `meta["triples"]` và tuyến tính hóa thành câu văn bản để BM25/Dense cũng chạy được; `load_erqa()` lấy mẫu 300 câu + trộn 100 đồ thị nhiễu. |
| Bộ truy hồi SG-RAG | — | [`src/trirag/retrievers/sgrag_lite.py`](../src/trirag/retrievers/sgrag_lite.py): tự cài đặt trọn vẹn thuật toán phân rã ràng buộc, biểu diễn nút trội, khớp đồ thị con sao-cầu, hợp nhất LightRAG KG và fusion `dense + graph_votes` (`SGRAGLiteRetriever`, `SGRAGRetriever`). |
| Cấu hình & Kiểm thử | — | [`configs/repro_sgrag_erqa.yaml`](../configs/repro_sgrag_erqa.yaml), [`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml), [`tests/test_retrievers_smoke.py`](../tests/test_retrievers_smoke.py) (smoke test xây dựng, lưu/nạp chỉ mục và truy hồi có đồ thị lẫn văn bản phẳng). |

---

## 3. Kiểm thử nhanh (Offline, 0 tốn API quota)

```bash
# Smoke test cho SG-RAG (sử dụng HashEmbedder, chạy hoàn toàn offline)
.venv/bin/pytest tests/test_retrievers_smoke.py -k "sgrag" -v
```

---

## 4. Hướng dẫn tái lập thực nghiệm SG-RAG (FB-ERQA & HotpotQA)

1. **Thực nghiệm (B3) — Tái lập trên FB-ERQA** ([`configs/repro_sgrag_erqa.yaml`](../configs/repro_sgrag_erqa.yaml)):
   ```bash
   # Dữ liệu đọc trực tiếp từ submodule third_party/SG-RAG/SG-RAG-EXAMPLES (không cần tải ngoài)
   .venv/bin/python scripts/prepare_data.py --config configs/repro_sgrag_erqa.yaml
   .venv/bin/python scripts/run_eval.py --config configs/repro_sgrag_erqa.yaml --methods bm25 --retrieval-only
   .venv/bin/python scripts/run_eval.py --config configs/repro_sgrag_erqa.yaml --methods sgrag
   .venv/bin/python scripts/make_tables.py --config configs/repro_sgrag_erqa.yaml
   .venv/bin/python scripts/error_sample.py --config configs/repro_sgrag_erqa.yaml
   ```

2. **Thực nghiệm (A) — So sánh chung trên HotpotQA** ([`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml)):
   ```bash
   .venv/bin/python scripts/prepare_data.py --config configs/hotpot_common.yaml
   .venv/bin/python scripts/run_eval.py --config configs/hotpot_common.yaml --methods sgrag
   ```

---

## 5. Kết quả thực nghiệm & Phân tích chuyên sâu

### 5.1. Thực nghiệm (B3) — Tái lập trên FB-ERQA (`n = 300`, 400 đồ thị con)

Xem bảng gốc tại [`results/repro_sgrag_erqa/summary.md`](../results/repro_sgrag_erqa/summary.md) và chi tiết 20 mẫu lỗi tại [`results/repro_sgrag_erqa/error_analysis.md`](../results/repro_sgrag_erqa/error_analysis.md).

- **Thiết lập**: 300 câu hỏi đa ràng buộc + 100 đồ thị nhiễu (tổng 400 đồ thị `.graphml`), embedding `BAAI/bge-m3`, sinh câu trả lời `gemini-3.1-flash-lite` (`qa_short`, `max_tokens = 64`), `context_token_budget = 2000`.

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 | index_s | index_llm_calls | index_mb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` *(retrieval-only)* | 300 | – | – | 86.7 | 86.7 | 87.7 | 87.7 | 79.3 | 83.1 | 1,915.8 | **0.9** | – | **0.0** | 0 | 1.6 |
| **`sgrag`** *(full)* | **300** | **87.7** | **88.4** | **95.3** | **95.3** | **95.0** | **95.0** | **88.9** | **91.2** | 1,996.7 | 80.4 | 6,242.2 | 680.4 | **0** | 10.8 |

- **Phân tích lỗi trên FB-ERQA (`35/300` câu có `F1 < 0.5`)**:
  - `missing_evidence`: **`0` (0.0%)** và `constraint_or_hop_omission`: **`0` (0.0%)** (vì mỗi câu hỏi gắn với 1 đồ thị con duy nhất).
  - `wrong_distractor`: **`14` (40.0%)** — bao gồm cả câu hỏi lỗi nguồn dữ liệu `erqa-0213` bị kẹt chuỗi lỗi API trong file CSV gốc của bộ dữ liệu (`[API调用失败] Error code: 400...`) và một số câu trùng nhiều điều kiện phim Mỹ / trường đại học Mỹ (`erqa-0296`, `erqa-0061`, `erqa-0272`).
  - `generation_or_hallucination`: **`21` (60.0%)** — `sgrag` đã đưa đúng đồ thị vàng vào ngữ cảnh nhưng LLM trả lời `"unknown"` hoặc chọn thực thể liên quan khác trong cùng đồ thị con khi thông tin cấu trúc dài chạm ngưỡng `2.000` tokens (VD `erqa-0089`, `erqa-0295`).
- **Kết luận FB-ERQA**: SG-RAG phát huy tối đa thế mạnh trên dữ liệu đồ thị có cấu trúc sạch, đạt **`EM = 87.7%`, `F1 = 88.4%`, `Evidence Recall = 95.3%`** (vượt `bm25` **+8.6 điểm** `EvidRecall` và **+9.6 điểm** `MRR`) mà **không tốn bất kỳ lời gọi LLM nào khi lập chỉ mục** (`0` calls, `10.8 MB`), độ trễ truy hồi chỉ `80.4 ms`.

### 5.2. Thực nghiệm (A) — So sánh trên HotpotQA văn bản phẳng (`n = 300`)

Xem bảng tổng hợp đủ 11 phương pháp tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md).

| Phương pháp | EM (%) | F1 (%) | EvidRec (%) | EvidAll (%) | Bridge EM / F1 | Comp EM / F1 | Retrieval p50 (ms) | Generation p50 (ms) | Index (s / LLM / MB) | `F1 < 0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `dense` | 57.0 | 68.7 | 91.8 | 84.3 | 46.0 / 60.1 | 68.0 / 77.2 | 400.8 | 1,549.5 | 4,159.9s / 0 / 14.0 | 86 |
| `hybrid` *(+ rerank)* | **59.3** | **71.7** | **95.2** | **90.3** | **50.0** / **64.3** | **68.7 / 79.0** | 1,245.8 | **1,223.8** | 0.5s / 0 / 17.9 | **76** |
| `lightrag` *(hybrid)* | 56.0 | 68.3 | 91.3 | 84.0 | **50.0** / 63.4 | 62.0 / 73.2 | 3,009.9 | 2,354.9 | 617.2s / 150 / 408.6 | 86 |
| `lightrag_naive` | 56.7 | 69.1 | 91.3 | 84.0 | 48.7 / 64.1 | 64.7 / 74.1 | 7.3 | 2,757.8 | 3.7s / 0 / 0.0 | 82 |
| `raptor` *(collapsed)* | 57.0 | 68.8 | 93.0 | 86.3 | 47.3 / 60.7 | 66.7 / 76.9 | **1.3** | 1,757.0 | 2,361.3s / 490 / 35.6 | 85 |
| **`sgrag`** | **56.7** | **69.3** | **92.8** | **87.3** | 48.0 / **63.7** | 65.3 / 74.9 | 850.2 | 5,275.9 | 3,432.2s / **0** / 127.1 | **82** |

#### Nhận xét chuyên sâu trên HotpotQA
1. **Đạt #2 toàn bảng về `Token F1` (`69.3%`) và `All-Evidence Recall` (`87.3%`)**: Dù chuyển sang văn bản Wikipedia phẳng không có `.graphml` sẵn, `sgrag` vẫn vượt cả `dense` (`68.7%` F1, `84.3%` EvidAll), `raptor` (`68.8%` F1, `86.3%` EvidAll), `lightrag` (`68.3%` F1, `84.0%` EvidAll) và `lightrag_naive` (`69.1%` F1, `84.0%` EvidAll), chỉ xếp sau `hybrid` RRF+Rerank (`71.7%` F1, `90.3%` EvidAll).
2. **Hiệu quả trên suy luận `bridge` & chi phí index `0` LLM**: Trên 150 câu `bridge`, `sgrag` đạt **`EvidAll = 77.3%`** (#2 toàn bảng, chỉ sau `hybrid` `80.7%`) và **`F1 = 63.7%`**, với tổng số câu sai `82/300` (ít lỗi nhất trong nhóm graph/tree, ngang `lightrag_naive` `82`). Việc tự trích thực thể–đồng xuất hiện giúp `sgrag` tốn **`0` lượt gọi LLM khi index** (tránh được chi phí `150–490` calls của LightRAG/RAPTOR), dù đổi lại thời gian mã hóa nút đồ thị bằng `bge-m3` trên CPU/GPU mất `3,432.2s` (`127.1 MB`).
3. **Giải thích độ lệch giữa `Recall@5` (`76.0%`) / `MRR` (`61.4%`) và `Evidence All` (`87.3%`)**: `SGRAGLiteRetriever` đặt tối đa 5 mục cấu trúc `kind="path"` lên trước các đoạn văn bản `kind="chunk"`; mỗi mục `path` gom nhiều `source_doc_ids` theo số cạnh nối với nút ứng viên, làm thứ tự danh sách `ranked_doc_ids` top-5 và `MRR` khác với thứ hạng `chunk` thuần túy, trong khi khi đóng gói toàn bộ `path + chunk` vào ngân sách `2.000` tokens (`1,823.4` tokens trung bình) thì độ phủ bằng chứng thực tế (`evidence_all`) đạt tới **`87.3%`**.
4. **Độ trễ sinh dài hơn (`5,275.9 ms` p50)**: Do ngữ cảnh kèm thêm danh sách các đường đi sao-cầu khá dài (`1,823.4` tokens so với `624.5` tokens của `hybrid`), `generation_ms_p50` cao hơn các phương pháp chỉ trả về `chunk` ngắn (`5,275.9 ms` vs `1,223.8–1,757.0 ms`), và có `56/82` lỗi rơi vào nhóm `generation_or_hallucination`.

---

### 5.3. Tổng kết ưu — nhược điểm & Khuyến nghị triển khai

- **Ưu điểm**: Xuất sắc trên bài toán **nhiều ràng buộc đồng thời trên đồ thị tri thức** (FB-ERQA: `88.4%` F1, `95.3%` EvidRec) và **suy luận đa bước multi-hop trên văn bản phẳng** (HotpotQA: #2 `Token F1 = 69.3%`, #2 `EvidAll = 87.3%`), hoàn toàn **`0` tốn chi phí LLM khi lập chỉ mục**.
- **Hạn chế**: Kích thước ngữ cảnh lớn (`1,823–1,997` tokens) làm tăng thời gian sinh câu trả lời (`5.3–6.2s` p50); thời gian mã hóa embedding toàn bộ nút đồ thị lúc index dài (`3,432.2s` trên 2.956 đoạn); trích xuất thực thể bằng rule trên văn bản phẳng kém chính xác hơn KG trích bằng LLM ở những câu thiếu cụm danh từ viết hoa rõ ràng.
- **Khuyến nghị**: Dùng **`sgrag`** cho kho dữ liệu đã có sẵn quan hệ thực thể / bảng / `.graphml`, hoặc bài toán hỏi đáp đa ràng buộc không cho phép tốn quota LLM lúc lập chỉ mục.

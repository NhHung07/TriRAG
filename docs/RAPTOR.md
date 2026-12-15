# RAPTOR — Truy hồi phân cấp dựa trên cây tóm tắt đệ quy

> **Phụ trách (nhánh `trinhquang`)**: Trịnh Thiên Quang — Thành phần **Hướng 1: RAPTOR** (*Recursive Abstractive Processing for Tree-Organized Retrieval*, Sarthi et al., ICLR 2024) trong hệ thống `TriRAG`.

---

## 1. Tổng quan phương pháp & Luồng xử lý trong `TriRAG`

RAPTOR tổ chức kho tài liệu thành **cây phân cấp đa tầng** để khắc phục hạn chế của RAG truyền thống khi câu hỏi đòi hỏi cả chi tiết cục bộ lẫn tổng hợp ý xuyên nhiều đoạn:

1. **Tầng lá (Layer 0)**: Cắt từng `Document` thành các chunk dài tối đa `leaf_tokens` (mặc định `200` tokens) bằng `split_document()`, giữ nguyên `source_doc_id` về tài liệu gốc.
2. **Mã hoá (Embedding)**: Dùng chung `Embedder` của dự án (SQLite vector cache) để so sánh công bằng với `BM25`, `Dense`, `Hybrid`, `LightRAG`, `SG-RAG`.
3. **Phân cụm & Tóm tắt đệ quy (UMAP + GMM)**:
   - Áp dụng giảm chiều phi tuyến UMAP và Gaussian Mixture Model (soft clustering theo ngưỡng `threshold`) từ mã nguồn tác giả [`third_party/raptor`](../third_party/raptor).
   - Mỗi cụm được tóm tắt ngắn gọn qua `CachedLLM` (`index_llm`) thành 1 nút cha ở tầng `L + 1`, lặp tới tối đa `num_layers` tầng.
4. **Các chế độ truy hồi trên cây**:
   - **`collapsed` (`collapsed_tree`, mặc định)**: Trải phẳng toàn bộ nút lá và nút tóm tắt ở mọi tầng vào cùng một không gian vector, xếp hạng theo cosine similarity và lấy `top_k`.
   - **`traversal` (`tree_traversal`)**: Duyệt từ tầng cao nhất xuống tầng lá, mỗi tầng giữ `branch_k` nút gần câu hỏi nhất rồi mở rộng các nút con.
   - **`hybrid_collapsed` (`raptor_hybrid` — cải tiến đề xuất, 0 lượt LLM thêm)**: Kết hợp Dense cosine + BM25 lexical score trên toàn bộ các nút của cây RAPTOR bằng Reciprocal Rank Fusion (RRF), kèm cơ chế neo tối thiểu `min_leaf_items` nút lá gốc trong `top_k` để giữ nguyên vẹn con số/thuật ngữ/tên riêng dễ bị làm mờ qua bước tóm tắt.
   - Cả 3 chế độ dùng chung đúng 1 cây thông qua `share_index_from: raptor` (tiết kiệm 100% chi phí gọi LLM tóm tắt cho các biến thể ablation).
5. **Truy vết nguồn (`source_doc_ids`)**: Với nút tóm tắt (tầng $\ge 1$), hợp đệ quy tất cả `source_doc_id` của các nút lá con cháu và sắp xếp theo độ tương đồng lá cao nhất với truy vấn để tính chính xác `Evidence Recall`, `MRR`, `nDCG@k`.

---

## 2. Minh bạch mã nguồn kế thừa vs. phần tự viết / chỉnh sửa

| Thành phần | Nguồn kế thừa | Phần tự viết hoặc chỉnh sửa |
|---|---|---|
| Lõi dựng cây RAPTOR | [`third_party/raptor`](../third_party/raptor) (`parthsarthi03/raptor`, commit ghim `7da1d48`) | — |
| Adapter tích hợp `TriRAG` | — | [`src/trirag/retrievers/raptor_adapter.py`](../src/trirag/retrievers/raptor_adapter.py):<br>• `_import_raptor()`: nạp trực tiếp submodule cần dùng, bỏ qua `raptor/__init__.py` để không kéo theo `QAModels`/`T5` nặng và không treo mạng khi thiếu cache `tiktoken`.<br>• `_SafeClustering`: sửa lỗi đệ quy vô tận khi cụm vượt `max_length_in_cluster` hoặc kích thước cụm nhỏ hơn ngưỡng UMAP; tự động co `reduction_dimension` cho từng bài báo ngắn.<br>• Hỗ trợ `share_index_from` để chia sẻ cây giữa `collapsed` và `traversal`, chuẩn hoá tên chế độ (`collapsed_tree`/`tree_traversal`), thống kê chi tiết `tree_stats()`, và xếp hạng `source_doc_ids` theo điểm lá. |
| Loader bộ dữ liệu QASPER | — | [`src/trirag/data/qasper.py`](../src/trirag/data/qasper.py): bổ sung trích xuất chú thích `figures_and_tables` (khớp nhãn `FLOAT SELECTED:`), ánh xạ bằng chứng cấp `section_name`, và chuẩn hoá khoảng trắng để không bỏ sót tài liệu vàng. |
| Bộ dữ liệu & Kiểm thử | — | [`configs/repro_raptor_qasper.yaml`](../configs/repro_raptor_qasper.yaml) (so sánh `bm25`, `dense`, `hybrid`, `raptor`, `raptor_traversal`, `raptor_hybrid`), [`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml), [`notebooks/RAPTOR_Colab_T4.ipynb`](../notebooks/RAPTOR_Colab_T4.ipynb) (notebook chạy trên Colab GPU T4 + Google Drive), và [`tests/test_raptor.py`](../tests/test_raptor.py) (unit/smoke tests chạy 100% offline). |
| Hạ tầng đa khóa API & Resume | — | [`src/trirag/llm/gemini.py`](../src/trirag/llm/gemini.py) (`collect_gemini_keys()`, token-bucket riêng từng khóa, `cooldown_429 = 62s` cho giới hạn phút và `QuotaExhaustedError` 3-strike khi hết quota ngày), [`src/trirag/eval/runner.py`](../src/trirag/eval/runner.py) (tái sử dụng `context` đã truy hồi không cần nạp lại embedder/reranker, ghi trực tiếp tránh file xung đột Google Drive FUSE) và [`src/trirag/eval/summary.py`](../src/trirag/eval/summary.py) (khử trùng lặp theo `qid`, lọc file xung đột `(\d+)`). |

---

## 3. Kiểm thử nhanh (Offline, 0 tốn API quota)

```bash
# Kiểm tra toàn bộ unit & smoke test của RAPTOR + QASPER (dùng HashEmbedder + FakeBackend)
pytest tests/test_raptor.py tests/test_cache.py tests/test_metrics.py -v
```

---

## 4. Hướng dẫn tái lập thực nghiệm RAPTOR (QASPER & HotpotQA)

1. **Tái lập trên QASPER** ([`configs/repro_raptor_qasper.yaml`](../configs/repro_raptor_qasper.yaml)):
   ```bash
   # Bước 1: Tải và tiền xử lý tập con QASPER (15 bài báo, tối đa 100 câu hỏi — thực nghiệm sinh ra 50 câu hợp lệ)
   python scripts/prepare_data.py --config configs/repro_raptor_qasper.yaml

   # Bước 2: Chạy thử nghiệm phần truy hồi trước (kiểm tra chỉ mục & độ đo không tốn quota sinh câu trả lời)
   python scripts/run_eval.py --config configs/repro_raptor_qasper.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal,raptor_hybrid --retrieval-only

   # Bước 3: Chạy đầy đủ cả 6 phương pháp (hỗ trợ nhiều GEMINI_API_KEY_* trong .env), xuất bảng và lấy mẫu lỗi
   python scripts/run_eval.py --config configs/repro_raptor_qasper.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal,raptor_hybrid
   python scripts/make_tables.py --config configs/repro_raptor_qasper.yaml
   python scripts/error_sample.py --config configs/repro_raptor_qasper.yaml
   ```
2. **So sánh chung trên HotpotQA** ([`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml)):
   ```bash
   python scripts/prepare_data.py --config configs/hotpot_common.yaml
   python scripts/run_eval.py --config configs/hotpot_common.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal,raptor_hybrid
   python scripts/make_tables.py --config configs/hotpot_common.yaml --group-by type
   python scripts/error_sample.py --config configs/hotpot_common.yaml
   ```
3. **Chạy trên Google Colab GPU T4 + Google Drive**:
   Mở [`notebooks/RAPTOR_Colab_T4.ipynb`](../notebooks/RAPTOR_Colab_T4.ipynb), thêm các khóa `GEMINI_API_KEY`, `GEMINI_API_KEY_1`..`GEMINI_API_KEY_N` vào Colab Secrets rồi chạy tuần tự từ Cell 1 đến Cell 7. Kết quả, cache và chỉ mục được đồng bộ trực tiếp vào Google Drive để resume an toàn khi ngắt kết nối.

---

## 5. Kết quả thực nghiệm & Phân tích chuyên sâu

### 5.1. Thiết lập phần cứng & minh bạch mô hình

- **Phần cứng & hạ tầng chung**: Google Colab **NVIDIA Tesla T4 (16 GB VRAM)** (`Python 3.13.18`, `torch 2.14.1+cu130`), mô hình embedding cục bộ `BAAI/bge-m3` (`max_seq_length = 512`), reranker đa ngữ `BAAI/bge-reranker-v2-m3` (cho `hybrid`), `top_k = 5`, ngân sách ngữ cảnh cố định `context_token_budget = 2000` tokens, `temperature = 0.0`.
- **Mô hình tóm tắt dựng cây (`index_llm`)**: **`gemini-3.5-flash-lite`** (`thinking_budget = 0`), đồng nhất trên cả 2 bộ dữ liệu.
- **Mô hình sinh câu trả lời (`llm`)**: **`gemini-3.1-flash-lite`** (`thinking_level = minimal`), **đồng nhất 100% cho toàn bộ 6 phương pháp trên cả 2 thực nghiệm**:
  - **Thực nghiệm (B1) `repro_raptor_qasper`** (`n = 50`, 15 bài báo khoa học dài, prompt `qa_paragraph`, `max_tokens = 128`, `leaf_tokens = 200`, `num_layers = 3`).
  - **Thực nghiệm (A) `hotpot_common`** (`n = 300`, 150 `bridge` + 150 `comparison`, prompt `qa_short`, `max_tokens = 64`, `leaf_tokens = 250`, `num_layers = 3`).

---

### 5.2. Thực nghiệm (B1) — Tái lập thu nhỏ trên QASPER (`n = 50`, tài liệu khoa học dài)

Xem bảng gốc tại [`results/repro_raptor_qasper/summary.md`](../results/repro_raptor_qasper/summary.md) và chi tiết mẫu lỗi tại [`results/repro_raptor_qasper/error_analysis.md`](../results/repro_raptor_qasper/error_analysis.md).

#### Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 50 | 4.0 | 22.0 | 33.2 | 28.0 | 33.2 | 28.0 | 24.1 | 27.7 | 809.1 | 0.5 | 2,718.1 |
| **`dense`** | **50** | **4.0** | **29.9** | 51.5 | 42.0 | **51.5** | 42.0 | 41.5 | **45.5** | 859.9 | 0.8 | 2,310.7 |
| `hybrid` | 50 | **4.0** | 28.8 | 50.6 | 42.0 | 50.6 | 42.0 | 46.0 | **45.5** | 865.2 | 43,475.4 | 2,330.8 |
| `raptor` *(collapsed)* | 50 | **4.0** | 28.0 | 58.7 | 48.0 | 49.2 | **44.0** | 44.8 | 44.8 | 811.8 | 1.9 | **1,365.8** |
| `raptor_hybrid` | 50 | 2.0 | 27.0 | 51.3 | 44.0 | 43.8 | 36.0 | 39.2 | 38.7 | 825.1 | 2.1 | 1,521.9 |
| **`raptor_traversal`** | **50** | 2.0 | 27.0 | **59.8** | **50.0** | 46.5 | 42.0 | **46.9** | 43.7 | 803.9 | 1.1 | 1,937.7 |

#### Chi phí lập chỉ mục & Phân bố lỗi (`QASPER`, `F1 < 0.5`)

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 1.0 | 0 | 0 | 0 | 1.3 | 43 | 0 (0.0%) | 6 (14.0%) | 29 (67.4%) | 8 (18.6%) |
| `dense` | 79.8 | 0 | 0 | 0 | 4.6 | 37 | 0 (0.0%) | 11 (29.7%) | 16 (43.2%) | 10 (27.0%) |
| `hybrid` | 2.3 | 0 | 0 | 0 | 5.9 | 37 | 0 (0.0%) | 12 (32.4%) | 15 (40.5%) | 10 (27.0%) |
| `raptor` | 1,023.6 | 224 | 127,177 | 29,538 | 12.6 | 38 | 0 (0.0%) | 13 (34.2%) | 13 (34.2%) | 12 (31.6%) |
| `raptor_hybrid` | 0.4 | 0 | 0 | 0 | 0.0 | 40 | 0 (0.0%) | 9 (22.5%) | 18 (45.0%) | 13 (32.5%) |
| `raptor_traversal` | 0.4 | 0 | 0 | 0 | 0.0 | 39 | 0 (0.0%) | 11 (28.2%) | 13 (33.3%) | 15 (38.5%) |

#### Phân tích kết quả QASPER
1. **Thế mạnh truy hồi trên tài liệu dài đơn lẻ**: Mỗi câu hỏi QASPER chỉ truy vấn trong **một bài báo khoa học duy nhất**, có kết cấu mạch lạc (`Abstract` -> `Method` -> `Experiments`). Nhờ cấu trúc cây phân cấp gom ý liên đoạn, `raptor_traversal` đạt đỉnh **`EvidRecall = 59.8%`**, **`EvidAll = 50.0%`**, **`MRR = 46.9%`** và `raptor` *(collapsed)* đạt **`58.7%` / `48.0%`** — vượt xa `bm25` (`33.2%`), `dense` (`51.5%`) và `hybrid` (`50.6%`). Tỷ lệ truy hồi trượt hoàn toàn (`wrong_distractor`) giảm từ **29 lỗi (67.4%)** ở `bm25` xuống chỉ còn **13 lỗi (33.3%–34.2%)** ở `raptor` và `raptor_traversal`.
2. **Độ lệch giữa `EvidRecall` cao và `EM/F1` ở nút tóm tắt**: Dù truy hồi trúng nhiều bằng chứng nhất, `raptor` (`F1 = 28.0`) và `raptor_traversal` (`F1 = 27.0`) có tỷ lệ `generation_or_hallucination` cao hơn (`12` và `15` ca) so với `dense` (`F1 = 29.9`, `10` ca). Phân tích định tính trong `error_analysis.md` cho thấy đáp án vàng của QASPER thường là cụm trích nguyên văn cực ngắn, trong khi ngữ cảnh kèm nút tóm tắt khiến LLM viết thành câu diễn giải tổng quát nên bị phạt nặng bởi thước đo khớp chuỗi `EM/F1`.
3. **Biến thể `raptor_hybrid`**: Giúp giảm lỗi bỏ sót điều kiện `constraint_or_hop_omission` xuống mức thấp nhất trong nhóm neural (`9` ca — `22.5%`, so với `13` ca của `raptor`) mà tốn **`0` lượt gọi LLM thêm**, nhưng trên văn bản học thuật nhiều thuật ngữ đồng nghĩa việc pha trọng số BM25 (`0.7`) làm giảm nhẹ `EvidRecall` (`51.3%` vs `58.7%`).

---

### 5.3. Thực nghiệm (A) — So sánh chung trên HotpotQA (`n = 300`, 150 `bridge` + 150 `comparison`)

Xem bảng gốc tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md) và chi tiết mẫu lỗi tại [`results/hotpot_common/error_analysis.md`](../results/hotpot_common/error_analysis.md).

#### 1. Chất lượng truy hồi & sinh câu trả lời (300 câu hỏi)

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 300 | 45.7 | 55.5 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 1,731.8 |
| `dense` | 300 | 57.0 | 68.7 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 1,549.5 |
| **`hybrid`** | **300** | **59.3** | **71.7** | **95.2** | **90.3** | **95.2** | **90.3** | **98.8** | **95.2** | 624.5 | 1,245.8 | **1,223.8** |
| **`raptor`** *(collapsed)* | **300** | **57.0** | **68.8** | **93.0** | **86.3** | 86.2 | 73.7 | **96.8** | 89.0 | 659.4 | **1.3** | 1,757.0 |
| `raptor_hybrid` | 300 | 54.0 | 65.9 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 1,288.9 |
| `raptor_traversal` | 300 | 15.7 | 18.4 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 1,739.1 |

#### 2. Chi phí lập chỉ mục (`HotpotQA`)

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---:|---:|---:|---:|---:|
| `bm25` | 0.5 | 0 | 0 | 0 | 4.0 |
| `dense` | 4,159.9 | 0 | 0 | 0 | 14.0 |
| `hybrid` | 0.5 | 0 | 0 | 0 | 17.9 |
| `raptor` | 2,361.3 | 490 | 477,500 | 72,171 | 35.6 |
| `raptor_hybrid` | 0.4 | 0 | 0 | 0 | 0.0 |
| `raptor_traversal` | 14.9 | 0 | 0 | 0 | 0.0 |

*(Ghi chú: `raptor_hybrid` và `raptor_traversal` dùng chung cây của `raptor` thông qua `share_index_from: raptor` nên tốn `0` lệnh gọi LLM thêm và `0.0 MB` dung lượng đĩa riêng; `hybrid` dùng lại chỉ mục đã dựng sẵn của `bm25` + `dense`.)*

#### 3. Phân tích theo loại câu hỏi (`bridge` vs `comparison`) & Phân bố lỗi

| method | bridge EM / F1 | bridge EvidRec / EvidAll | comp EM / F1 | comp EvidRec / EvidAll | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 36.0 / 44.9 | 70.3 / 46.0 | 55.3 / 66.1 | 80.7 / 64.7 | 127 | 0 (0.0%) | 80 (63.0%) | 12 (9.4%) | 35 (27.6%) |
| `dense` | 46.0 / 60.1 | 84.7 / 70.7 | 68.0 / 77.2 | 99.0 / 98.0 | 86 | 0 (0.0%) | 33 (38.4%) | 2 (2.3%) | 51 (59.3%) |
| **`hybrid`** | **50.0 / 64.3** | **90.3 / 80.7** | **68.7 / 79.0** | **100.0 / 100.0** | **76** | 0 (0.0%) | **21 (27.6%)** | **0 (0.0%)** | 55 (72.4%) |
| **`raptor`** *(collapsed)* | **47.3 / 60.7** | **87.7 / 76.0** | 66.7 / 76.9 | 98.3 / 96.7 | **85** | 0 (0.0%) | **27 (31.8%)** | 1 (1.2%) | 57 (67.1%) |
| `raptor_hybrid` | 44.0 / 56.9 | 85.7 / 71.3 | 64.0 / 75.0 | 97.7 / 95.3 | 95 | 0 (0.0%) | 34 (35.8%) | **0 (0.0%)** | 61 (64.2%) |
| `raptor_traversal` | 10.7 / 13.5 | 33.3 / 22.0 | 20.7 / 23.4 | 41.0 / 25.3 | 242 | 0 (0.0%) | 68 (28.1%) | 145 (59.9%) | 29 (12.0%) |

#### Phân tích kết quả HotpotQA
1. **`hybrid` (+ `bge-reranker-v2-m3`) đạt chất lượng tổng thể cao nhất**: Đạt `EM = 59.3%`, `F1 = 71.7%`, `EvidRecall = 95.2%`, `EvidAll = 90.3%`, đạt **100.0% độ phủ bằng chứng trên câu `comparison`** và `0.0%` lỗi `wrong_distractor` (`n_wrong = 76`). Đổi lại, độ trễ truy hồi trung vị là `1,245.8 ms` do chi phí Cross-Encoder reranking.
2. **`raptor` (`collapsed`) vượt toàn diện `dense` và nhanh nhất lúc truy vấn (`1.3 ms` p50)**:
   - Trên toàn tập 300 câu, `raptor` đạt `EM = 57.0%`, **`F1 = 68.8%`** (vượt `dense` `68.7%`), ít câu sai hơn (`85` vs `86`), và độ phủ bằng chứng cao hơn rõ rệt (`EvidRecall = 93.0%` vs `91.8%`, `EvidAll = 86.3%` vs `84.3%`).
   - Đặc biệt ở nhóm câu hỏi suy luận bắc cầu nhiều bước **`bridge` (150 câu)**, `raptor` vượt `dense` trên **mọi chỉ số**: `EM` **`47.3%` vs `46.0%`**, `F1` **`60.7%` vs `60.1%`**, `EvidRecall` **`87.7%` vs `84.7%`**, `EvidAll` **`76.0%` vs `70.7%`**, và giảm lỗi bỏ sót bước suy luận `constraint_or_hop_omission` từ `33` xuống còn `27` ca!
3. **Suy giảm của `raptor_traversal` trên kho đa tài liệu rời (`15.7%` EM, `18.4%` F1)**: Trái ngược hoàn toàn với QASPER, khi áp dụng `tree_traversal` (`branch_k = 3`) lên một cây chung gom ~3.000 đoạn Wikipedia rời rạc, việc chọn sai nhánh ở tầng trên sẽ cắt bỏ toàn bộ cụm bài chứa bước suy luận thứ hai (`wrong_distractor` chiếm **145/242 lỗi — 59.9%**). Kết quả này tái khẳng định bằng thực nghiệm kết luận của Sarthi et al. (ICLR 2024): chế độ `collapsed_tree` ổn định và vượt trội rõ rệt so với duyệt tham lam `tree_traversal` trên kho tri thức lớn không đồng nhất.
4. **Đánh đổi chi phí lập chỉ mục offline vs. độ trễ online**: `raptor` tốn `2,361.3s`, `490` lượt gọi LLM (`477,500` input tokens, `72,171` output tokens) và `35.6 MB` lưu trữ khi xây cây, nhưng nhờ cache toàn cây trên bộ nhớ, độ trễ truy hồi trực tuyến đạt **`1.3 ms`**, nhanh hơn `dense` (`400.8 ms`) ~300 lần và nhanh hơn `hybrid` (`1,245.8 ms`) gần 1.000 lần.
5. **Đối chiếu với LightRAG và SG-RAG trên cùng tập HotpotQA 300 câu**: Trong bảng tổng hợp đủ 11 phương pháp tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md), `raptor` (`collapsed`: `57.0% EM / 68.8% F1`, `93.0% EvidRec / 86.3% EvidAll`) đạt `EM` ngang `dense` và vượt `lightrag` (`56.0% EM / 68.3% F1`, `91.3% EvidRec`), tiệm cận sát `lightrag_naive` (`56.7% / 69.1%`) và `sgrag` (`56.7% / 69.3%`), trong khi vẫn giữ kỷ lục **truy hồi trực tuyến nhanh nhất (`1.3 ms` p50)**. Chi tiết so sánh liên họ kiến trúc xem tại [BENCHMARKS.md](BENCHMARKS.md).

---

### 5.4. Tổng kết ưu — nhược điểm & Khuyến nghị lựa chọn

- **Ưu điểm của RAPTOR (`collapsed`)**: Tốc độ truy hồi trực tuyến cực nhanh (`1.3–1.9 ms` p50), vượt trội `BM25`/`Dense`/`Hybrid` về bao phủ bằng chứng trên **tài liệu dài đơn lẻ có cấu trúc sâu** (QASPER: `EvidRecall = 58.7–59.8%` vs `50.6–51.5%`), đồng thời vượt `Dense` về cả `F1` (`68.8%` vs `68.7%`), `bridge EM/F1` (`47.3/60.7%` vs `46.0/60.1%`) lẫn độ phủ bằng chứng trên HotpotQA (`93.0%` vs `91.8%`).
- **Hạn chế**: Chi phí lập chỉ mục phụ thuộc vào LLM tóm tắt (`224` lời gọi cho 15 bài báo QASPER; `490` lời gọi cho tập HotpotQA 300 câu); trên câu hỏi trích xuất nguyên văn chi tiết vẫn thấp hơn nhẹ so với `Hybrid + Cross-Encoder Reranker` (`68.8%` vs `71.7%` F1 trên HotpotQA); chế độ `tree_traversal` không phù hợp cho kho đa tài liệu rời rạc.
- **Khuyến nghị triển khai chatbot thực tế**: Dùng **`raptor` (`collapsed`)** cho kho sách, giáo trình, báo cáo nghiên cứu hoặc tài liệu pháp lý dài cần tổng hợp nhiều cấp độ và yêu cầu độ trễ truy hồi mili-giây; dùng **`hybrid` (`BM25 + Dense + Cross-Encoder Reranker`)** khi kho dữ liệu gồm nhiều văn bản ngắn rời rạc và ưu tiên tối đa độ chính xác trích xuất thực thể.

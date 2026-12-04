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

- **Phần cứng & hạ tầng chung**: Google Colab **NVIDIA Tesla T4 (16 GB VRAM)** (`Python 3.13.16`, `torch 2.14.1+cu130`), mô hình embedding cục bộ `BAAI/bge-m3` (`max_seq_length = 512`), reranker đa ngữ `BAAI/bge-reranker-v2-m3` (cho `hybrid`), `top_k = 5`, ngân sách ngữ cảnh cố định `context_token_budget = 2000` tokens, `temperature = 0.0`.
- **Mô hình tóm tắt dựng cây (`index_llm`)**: `gemini-3.5-flash-lite` (`thinking_budget = 0`).
- **Mô hình sinh câu trả lời (`llm`)**:
  - **Thực nghiệm (B1) `repro_raptor_qasper` (`n = 50`, 15 bài báo khoa học)**: toàn bộ 6 phương pháp (`bm25`, `dense`, `hybrid`, `raptor`, `raptor_hybrid`, `raptor_traversal`) được sinh câu trả lời đồng nhất bằng `gemini-2.5-flash` (prompt `qa_paragraph`, `max_tokens = 128`, `leaf_tokens = 200`, `num_layers = 3`).
  - **Thực nghiệm (A) `hotpot_common` (`n = 300`, 150 `bridge` + 150 `comparison`)**: do Google ngừng cấp quyền gọi `gemini-2.5-flash` trên các khóa AI Studio mới (trả lỗi `404`), toàn bộ `300 × 6` câu hỏi trên HotpotQA đã được loại bỏ phần sinh cũ và chạy lại **đồng nhất 100% bằng `gemini-3.5-flash-lite`** (prompt `qa_short`, `max_tokens = 64`, `leaf_tokens = 250`, `num_layers = 3`) nhằm bảo đảm so sánh công bằng tuyệt đối.

---

### 5.2. Thực nghiệm (B1) — Tái lập thu nhỏ trên QASPER (`n = 50`, tài liệu khoa học dài)

Xem bảng gốc tại [`results/repro_raptor_qasper/summary.md`](../results/repro_raptor_qasper/summary.md) và chi tiết mẫu lỗi tại [`results/repro_raptor_qasper/error_analysis.md`](../results/repro_raptor_qasper/error_analysis.md).

#### Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 50 | 6.0 | 22.2 | 33.2 | 28.0 | 33.2 | 28.0 | 24.1 | 27.7 | 809.1 | 0.5 | 5,985.6 |
| **`dense`** | **50** | **10.0** | **33.2** | 51.5 | 42.0 | **51.5** | 42.0 | 41.5 | **45.5** | 859.9 | 0.8 | 5,987.3 |
| `hybrid` | 50 | 8.0 | 31.6 | 50.6 | 42.0 | 50.6 | 42.0 | 46.0 | **45.5** | 865.2 | 43,475.4 | 576.5 |
| `raptor` *(collapsed)* | 50 | 4.0 | 28.9 | 58.7 | 48.0 | 49.2 | **44.0** | 44.8 | 44.8 | 811.8 | 1.9 | 5,904.5 |
| `raptor_hybrid` | 50 | 6.0 | 30.5 | 51.3 | 44.0 | 43.8 | 36.0 | 39.2 | 38.7 | 825.1 | 2.1 | 6,011.1 |
| **`raptor_traversal`** | **50** | 6.0 | 27.3 | **59.8** | **50.0** | 46.5 | 42.0 | **46.9** | 43.7 | 803.9 | 1.1 | 6,003.1 |

#### Chi phí lập chỉ mục & Phân bố lỗi (`QASPER`, `F1 < 0.5`)

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb | n_wrong | missing_evidence | constraint_or_hop_omission | wrong_distractor | generation_or_hallucination |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 1.0 | 0 | 0 | 0 | 1.3 | 40 | 0 (0.0%) | 6 (15.0%) | 29 (72.5%) | 5 (12.5%) |
| `dense` | 79.8 | 0 | 0 | 0 | 4.6 | 37 | 0 (0.0%) | 11 (29.7%) | 14 (37.8%) | 12 (32.4%) |
| `hybrid` | 2.3 | 0 | 0 | 0 | 5.9 | 35 | 0 (0.0%) | 11 (31.4%) | 13 (37.1%) | 11 (31.4%) |
| `raptor` | 1,023.6 | 224 | 127,177 | 29,538 | 12.6 | 38 | 0 (0.0%) | 11 (28.9%) | 12 (31.6%) | 15 (39.5%) |
| `raptor_hybrid` | 0.4 | 0 | 0 | 0 | 0.0 | 37 | 0 (0.0%) | 8 (21.6%) | 17 (45.9%) | 12 (32.4%) |
| `raptor_traversal` | 0.4 | 0 | 0 | 0 | 0.0 | 38 | 0 (0.0%) | 10 (26.3%) | 12 (31.6%) | 16 (42.1%) |

#### Phân tích kết quả QASPER
1. **Thế mạnh truy hồi trên tài liệu dài đơn lẻ**: Mỗi câu hỏi QASPER chỉ truy vấn trong **một bài báo khoa học duy nhất**, có kết cấu mạch lạc (`Abstract` -> `Method` -> `Experiments`). Nhờ cấu trúc cây phân cấp gom ý liên đoạn, `raptor_traversal` đạt đỉnh **`EvidRecall = 59.8%`**, **`EvidAll = 50.0%`**, **`MRR = 46.9%`** và `raptor` *(collapsed)* đạt **`58.7%` / `48.0%`** — bỏ xa `bm25` (`33.2%`), `dense` (`51.5%`) và `hybrid` (`50.6%`). Tỷ lệ truy hồi trượt hoàn toàn (`wrong_distractor`) giảm từ **29/40 lỗi (72.5%)** ở `bm25` xuống chỉ còn **12 lỗi (31.6%)** ở hai chế độ RAPTOR gốc.
2. **Độ lệch giữa `EvidRecall` cao và `EM/F1` ở nút tóm tắt**: Dù truy hồi trúng nhiều bằng chứng nhất, `raptor` và `raptor_traversal` có tỷ lệ lỗi `generation_or_hallucination` cao hơn (`15` và `16` ca). Phân tích định tính trong `error_analysis.md` cho thấy nguyên nhân kép: (a) đáp án vàng của QASPER thường là cụm trích nguyên văn cực ngắn (ví dụ `'seven'`, `'UM Inventory'`, `'BOW-Tags, BOW-KL(Tags), BOW-All, GloVe'`), trong khi ngữ cảnh kèm nút tóm tắt khiến LLM viết thành câu diễn giải dài hoặc khái quát hóa theo chủ đề nên bị phạt nặng bởi thước đo khớp chuỗi `EM/F1`; (b) một số câu trả lời đúng về mặt ngữ nghĩa nhưng diễn đạt đầy đủ câu khiến điểm token-F1 dưới 0.5.
3. **Tác động của cải tiến `raptor_hybrid`**: Khi neo thêm xếp hạng từ khóa BM25 và bắt buộc giữ tối thiểu 1 nút lá gốc (`min_leaf_items = 1`), `raptor_hybrid` giảm lỗi thiếu ý `constraint_or_hop_omission` từ `11` xuống còn `8`, giúp cải thiện `F1` từ `28.9` lên **`30.5`** và `EM` từ `4.0` lên **`6.0`** với **0 lời gọi LLM bổ sung** khi lập chỉ mục.

---

### 5.3. Thực nghiệm (A) — So sánh chung trên HotpotQA (`n = 300`, 150 `bridge` + 150 `comparison`)

Xem bảng gốc tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md) và chi tiết mẫu lỗi tại [`results/hotpot_common/error_analysis.md`](../results/hotpot_common/error_analysis.md).

#### 1. Chất lượng truy hồi & sinh câu trả lời (300 câu hỏi)

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 300 | 40.7 | 50.1 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 3,078.4 |
| `dense` | 300 | 55.7 | 66.5 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 2,461.2 |
| **`hybrid`** | **300** | **56.0** | **67.5** | **95.2** | **90.3** | **95.2** | **90.3** | **98.8** | **95.2** | 624.5 | 1,245.8 | 3,010.6 |
| `raptor` *(collapsed)* | 300 | 53.7 | 64.2 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | **1.3** | 3,266.9 |
| `raptor_hybrid` | 300 | 51.3 | 61.8 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 3,121.4 |
| `raptor_traversal` | 300 | 15.0 | 16.8 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 3,142.7 |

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
| `bm25` | 32.7 / 42.7 | 70.3 / 46.0 | 48.7 / 57.6 | 80.7 / 64.7 | 142 | 0 (0.0%) | 85 (59.9%) | 12 (8.5%) | 45 (31.7%) |
| `dense` | **49.3** / 62.0 | 84.7 / 70.7 | 62.0 / 70.9 | 99.0 / 98.0 | 94 | 0 (0.0%) | 32 (34.0%) | 2 (2.1%) | 60 (63.8%) |
| **`hybrid`** | **49.3 / 62.6** | **90.3 / 80.7** | **62.7 / 72.4** | **100.0 / 100.0** | **90** | 0 (0.0%) | **21 (23.3%)** | **0 (0.0%)** | 69 (76.7%) |
| `raptor` *(collapsed)* | 45.3 / 58.1 | 87.7 / 76.0 | 62.0 / 70.2 | 98.3 / 96.7 | 99 | 0 (0.0%) | 28 (28.3%) | 1 (1.0%) | 70 (70.7%) |
| `raptor_hybrid` | 43.3 / 54.8 | 85.7 / 71.3 | 59.3 / 68.8 | 97.7 / 95.3 | 108 | 0 (0.0%) | 36 (33.3%) | 0 (0.0%) | 72 (66.7%) |
| `raptor_traversal` | 10.7 / 13.0 | 33.3 / 22.0 | 19.3 / 20.6 | 41.0 / 25.3 | 248 | 0 (0.0%) | 69 (27.8%) | 146 (58.9%) | 33 (13.3%) |

#### Phân tích kết quả HotpotQA
1. **`hybrid` (+ `bge-reranker-v2-m3`) đạt chất lượng tổng thể cao nhất**: Đạt `EM = 56.0%`, `F1 = 67.5%`, `EvidRecall = 95.2%`, `EvidAll = 90.3%`, đặc biệt đạt **100.0% độ phủ bằng chứng trên câu `comparison`** và loại bỏ hoàn toàn lỗi `wrong_distractor` (`0.0%`). Đổi lại, độ trễ truy hồi trung vị là `1,245.8 ms` do chi phí chấm lại chéo của Cross-Encoder.
2. **`raptor` (`collapsed`) nhanh nhất lúc truy vấn (`1.3 ms` p50) và vượt `dense` về độ phủ bằng chứng**: Trên toàn tập 300 câu, `raptor` đạt `EvidRecall = 93.0%` / `EvidAll = 86.3%` so với `91.8%` / `84.3%` của `dense`, đặc biệt rõ ở nhóm suy luận bắc cầu **`bridge`** (`EvidRecall` **87.7% vs 84.7%**, `EvidAll` **76.0% vs 70.7%**). Việc nút cha gộp ngữ nghĩa của nhiều bài Wikipedia gần nhau giúp bắc cầu qua thực thể trung gian tốt hơn. Tuy nhiên, `EM/F1` của `raptor` (`53.7 / 64.2`) thấp hơn nhẹ `dense` (`55.7 / 66.5`) do nút tóm tắt giữ mức trừu tượng, đôi khi làm mất chi tiết tên riêng/con số cụ thể cho bài toán hỏi đáp ngắn (`generation_or_hallucination` tăng từ 60 lên 70 ca).
3. **Suy giảm của `raptor_traversal` trên kho đa tài liệu rời (`15.0%` EM, `16.8%` F1)**: Trái ngược hoàn toàn với QASPER, khi áp dụng `tree_traversal` (`branch_k = 3`) lên một cây chung gom ~3.000 đoạn Wikipedia rời rạc, việc chọn sai nhánh ở tầng trên sẽ cắt bỏ toàn bộ cụm bài chứa bước suy luận thứ hai (`wrong_distractor` tăng vọt lên **146/248 lỗi — 58.9%**). Kết quả này tái khẳng định bằng thực nghiệm kết luận của Sarthi et al. (ICLR 2024): chế độ `collapsed_tree` ổn định và vượt trội rõ rệt so với duyệt tham lam `tree_traversal` trên kho tri thức lớn không đồng nhất.
4. **Đánh đổi chi phí lập chỉ mục offline vs. độ trễ online**: `raptor` tốn `2,361.3s`, `490` lượt gọi LLM (`477,500` input tokens, `72,171` output tokens) và `35.6 MB` lưu trữ khi xây cây (cộng thời gian embed vector dùng chung), nhưng nhờ cache toàn cây trên RAM/ổ cứng, độ trễ truy hồi trực tuyến đạt **`1.3 ms`**, nhanh hơn `dense` (`400.8 ms`) và `hybrid` (`1,245.8 ms`) hàng trăm lần.

---

### 5.4. Tổng kết ưu — nhược điểm & Khuyến nghị lựa chọn

- **Ưu điểm của RAPTOR (`collapsed`)**: Tốc độ truy hồi trực tuyến cực nhanh (`1.3–1.9 ms` p50), vượt trội `BM25`/`Dense`/`Hybrid` về bao phủ bằng chứng trên **tài liệu dài đơn lẻ có cấu trúc sâu** (QASPER: `EvidRecall = 58.7–59.8%` vs `50.6–51.5%`), và cải thiện độ phủ hop bắc cầu so với `Dense` thuần trên HotpotQA (`87.7%` vs `84.7%`).
- **Hạn chế**: Chi phí lập chỉ mục phụ thuộc vào LLM tóm tắt (`224` lời gọi cho 15 bài báo QASPER; `490` lời gọi cho tập HotpotQA 300 câu); ngôn từ tóm tắt có xu hướng diễn giải khái quát nên kém sắc nét ở các tác vụ trích xuất chính xác tên riêng/số liệu (`EM` thấp hơn `Hybrid` + Reranker trên HotpotQA); chế độ `tree_traversal` không phù hợp cho kho đa tài liệu rời rạc.
- **Khuyến nghị triển khai chatbot thực tế**: Dùng **`raptor` (`collapsed`)** cho kho sách, giáo trình, báo cáo nghiên cứu hoặc tài liệu pháp lý dài cần tổng hợp nhiều cấp độ; dùng **`hybrid` (`BM25 + Dense + Cross-Encoder Reranker`)** khi kho dữ liệu gồm nhiều văn bản ngắn rời rạc và đòi hỏi độ chính xác trích xuất thực thể cao.

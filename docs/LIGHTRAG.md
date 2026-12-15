# LightRAG — Truy hồi dựa trên đồ thị tri thức hai cấp & biểu diễn vector

> **Phụ trách (nhánh `nhathung`)**: Thành phần **Hướng 2: LightRAG** (*Simple and Fast Retrieval-Augmented Generation*, Guo et al., Findings of EMNLP 2025) trong hệ thống `TriRAG`.

---

## 1. Tổng quan phương pháp & Luồng xử lý trong `TriRAG`

LightRAG khắc phục hai nhược điểm của RAG phân mảnh truyền thống (chia đoạn độc lập, mất liên kết giữa thực thể xuyên tài liệu) và GraphRAG nặng nề bằng cách kết hợp **đồ thị tri thức (Knowledge Graph)** với **tìm kiếm vector đa mức**:

1. **Phân đoạn & trích xuất đồ thị tri thức khi lập chỉ mục (`index_llm`)**:
   - Văn bản được chia thành các chunk dài tối đa `chunk_token_size = 1200` tokens (gối `chunk_overlap_token_size = 100`, `max_gleaning = 0`).
   - Gọi `CachedLLM` (`gemini-3.5-flash-lite`) trích xuất thực thể (*entities*) và quan hệ (*relationships*), đồng thời nhúng chunk/entity/relationship bằng `Embedder` dùng chung (`BAAI/bge-m3`, vector cache SQLite).
   - Toàn bộ các biến thể truy hồi (`local`, `global`, `naive`) dùng chung chỉ mục đã lập của `lightrag` (`hybrid`) qua `share_index_from: lightrag` (`0` lượt gọi LLM thêm).
2. **4 chế độ truy hồi được khảo sát (Ablation)**:
   - **`lightrag` (`hybrid`, mặc định)**: Trích xuất cả *low-level keywords* (thực thể cụ thể) và *high-level keywords* (chủ đề/quan hệ tổng quát), kết hợp kết quả đồ thị (`local` + `global`) và vector `chunks`.
   - **`lightrag_local`**: Tập trung vào *low-level keywords* để tìm thực thể cụ thể và các quan hệ/đoạn lân cận.
   - **`lightrag_global`**: Tập trung vào *high-level keywords* để tìm các quan hệ và khái niệm tổng quát xuyên kho tài liệu.
   - **`lightrag_naive`**: Tìm kiếm vector thuần túy trên các `chunks` (bỏ qua bước gọi LLM tách từ khóa và truy vấn đồ thị lúc truy hồi).
3. **Tách ngữ cảnh & truy vết nguồn công bằng (`query_data`)**:
   - Adapter [`LightRAGRetriever`](../src/trirag/retrievers/lightrag_adapter.py) sử dụng `rag.query_data()` thay vì `query()` để **không gọi LLM sinh câu trả lời riêng của LightRAG**, mà tách riêng `chunks` (`max_chunk_tokens = 280`, đặt lên đầu theo thang điểm `1/(i+1)`), `relationships` (`0.5/(j+1)`) và `entities` (`0.25/(k+1)`), đóng gói đúng ngân sách `context_token_budget = 2000` qua [`Generator`](../src/trirag/generation/generator.py) dùng chung.
   - Truy vết `source_doc_ids` qua `file_path` (hỗ trợ tách `<SEP>`, dấu phẩy/chấm phẩy/xuống dòng) và fallback qua `source_id -> chunk_to_doc` đọc từ `kv_store_text_chunks.json`.

---

## 2. Minh bạch mã nguồn kế thừa vs. phần tự viết / chỉnh sửa

| Thành phần | Nguồn kế thừa | Phần tự viết hoặc chỉnh sửa |
|---|---|---|
| Lõi đồ thị & lưu trữ LightRAG | Gói `lightrag-hku` | — |
| Adapter tích hợp `TriRAG` | — | [`src/trirag/retrievers/lightrag_adapter.py`](../src/trirag/retrievers/lightrag_adapter.py):<br>• Bọc async `_llm_func` (nối `CachedLLM`) và `_embed_func` (nối `Embedder` dùng chung với cờ `is_query`), giới hạn đồng thời qua `max_async` và `embedding_max_async`.<br>• `_OfflineTokenizerImpl`: tokenizer dự phòng thread-safe khi chạy offline chưa có cache `tiktoken`.<br>• Hỗ trợ `share_index_from` dùng chung đồ thị đã lập giữa 4 chế độ `hybrid`/`local`/`global`/`naive`.<br>• Resume lập chỉ mục an toàn qua `kv_store_doc_status.json`: chỉ chèn các tài liệu chưa có `status == "processed"`, vẫn giữ nguyên tập `valid_doc_ids` đầy đủ.<br>• Dùng `query_data()` + fallback sang `naive` khi truy vấn KG rỗng; chuẩn hóa `chunks`/`relationships`/`entities` kèm `_resolve_sources()` để đo chính xác `Evidence Recall`, `MRR`, `nDCG@k`. |
| Chấm cặp & Kiểm thử | — | [`src/trirag/eval/judge.py`](../src/trirag/eval/judge.py) (`_parse()` khôi phục JSON thiếu ngoặc `}` cuối hoặc dấu ngoặc kép chưa thoát trong `"reason"`), [`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml), [`configs/repro_lightrag_ud.yaml`](../configs/repro_lightrag_ud.yaml), [`configs/demo_vi.yaml`](../configs/demo_vi.yaml), [`configs/repro_sgrag_erqa.yaml`](../configs/repro_sgrag_erqa.yaml), [`tests/test_lightrag.py`](../tests/test_lightrag.py), [`tests/test_metrics.py`](../tests/test_metrics.py) và [`tests/test_retrievers_smoke.py`](../tests/test_retrievers_smoke.py). |

---

## 3. Kiểm thử nhanh (Offline, 0 tốn API quota)

```bash
# Kiểm tra toàn bộ unit & smoke test của LightRAG (dùng HashEmbedder + FakeBackend)
.venv/bin/python -m pytest tests/test_lightrag.py tests/test_retrievers_smoke.py -k "lightrag or split_sources" -v
```

---

## 4. Hướng dẫn tái lập thực nghiệm LightRAG

1. **Đánh giá đầy đủ Retrieval + Generation trên HotpotQA** ([`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml)):
   ```bash
   .venv/bin/python scripts/prepare_data.py --config configs/hotpot_common.yaml
   .venv/bin/python scripts/run_eval.py --config configs/hotpot_common.yaml --methods lightrag,lightrag_local,lightrag_global,lightrag_naive
   .venv/bin/python scripts/make_tables.py --config configs/hotpot_common.yaml --group-by type
   .venv/bin/python scripts/error_sample.py --config configs/hotpot_common.yaml
   ```
   *(Nếu chỉ muốn đo nhanh phần truy hồi không gọi LLM sinh câu trả lời, thêm cờ `--retrieval-only`; sau đó có thể chạy lại bỏ cờ này để tái sử dụng `context` đã lưu và bổ sung bước sinh `EM`/`F1`.)*

2. **Tái lập trên UltraDomain (cần generator + LLM-as-a-Judge, không có `gold_doc_ids`)** ([`configs/repro_lightrag_ud.yaml`](../configs/repro_lightrag_ud.yaml)):
   ```bash
   .venv/bin/python scripts/prepare_data.py --config configs/repro_lightrag_ud.yaml
   .venv/bin/python scripts/run_eval.py --config configs/repro_lightrag_ud.yaml --methods dense,lightrag,lightrag_naive --judge-pair lightrag,dense
   .venv/bin/python scripts/run_eval.py --config configs/repro_lightrag_ud.yaml --methods lightrag,lightrag_naive --judge-pair lightrag,lightrag_naive
   .venv/bin/python scripts/make_tables.py --config configs/repro_lightrag_ud.yaml
   ```

---

## 5. Kết quả thực nghiệm Toàn diện trên HotpotQA (`n = 300`)

Xem bảng đầy đủ 11 phương pháp tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md) và các mẫu lỗi chi tiết tại [`results/hotpot_common/error_analysis.md`](../results/hotpot_common/error_analysis.md).

### 5.1. Thiết lập lập chỉ mục, truy hồi & sinh câu trả lời
- **Kho dữ liệu**: HotpotQA `dev` (`distractor`), `300` câu hỏi (`150 bridge` + `150 comparison`), `2.956` đoạn tài liệu Wikipedia.
- **Mô hình**: Embedding cục bộ `BAAI/bge-m3` (`max_seq_length = 512`), `index_llm = gemini-3.5-flash-lite` (`max_async = 2`, `embedding_max_async = 2`), model sinh câu trả lời dùng chung `gemini-3.1-flash-lite` (`thinking_level = minimal`, `prompt = qa_short`, `max_tokens = 64`, `temperature = 0.0`, `context_token_budget = 2000`).
- **Chi phí lập chỉ mục (`lightrag`)**: `617.2s`, `150` lời gọi LLM (`280,729` input tokens, `84,407` output tokens), dung lượng `408.6 MB`. Ba chế độ `lightrag_local`, `lightrag_global`, `lightrag_naive` dùng chung chỉ mục (`0` LLM call thêm, `0.0 MB` đĩa riêng, `3.4–3.9s` khởi tạo).

### 5.2. So sánh End-to-End 4 biến thể LightRAG và các đại diện hệ thống (`n = 300`)

| method | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 45.7 | 55.5 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 1,731.8 |
| `dense` | 57.0 | 68.7 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 1,549.5 |
| **`hybrid`** *(+ rerank)* | **59.3** | **71.7** | **95.2** | **90.3** | **95.2** | **90.3** | **98.8** | **95.2** | 624.5 | 1,245.8 | **1,223.8** |
| **`lightrag`** *(hybrid)* | 56.0 | 68.3 | 91.3 | 84.0 | 87.5 | 77.0 | 94.7 | 86.9 | 1,978.9 | 3,009.9 | 2,354.9 |
| **`lightrag_naive`** | **56.7** | **69.1** | 91.3 | 84.0 | **88.3** | **78.7** | **95.0** | **88.7** | **1,374.4** | **7.3** | 2,757.8 |
| `lightrag_local` | 53.7 | 65.9 | 87.7 | 78.0 | 85.2 | 73.3 | 94.3 | 85.8 | 1,972.3 | 225.1 | 3,420.7 |
| `lightrag_global` | 31.7 | 36.8 | 49.0 | 35.0 | 46.7 | 30.7 | 59.9 | 48.6 | 1,982.2 | 236.7 | 2,763.4 |
| `raptor` *(collapsed)* | 57.0 | 68.8 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | **1.3** | 1,757.0 |
| `sgrag` | **56.7** | 69.3 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 | 5,275.9 |

### 5.3. Phân tích theo loại câu hỏi (`bridge` vs `comparison`) & Phân bố lỗi End-to-End

| method | bridge EM / F1 | bridge EvidRec / EvidAll | comp EM / F1 | comp EvidRec / EvidAll | n_incomplete (`EvidAll < 1`) | n_wrong (`F1 < 0.5`) | hop_omission | wrong_distractor | gen_or_halluc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`lightrag`** *(hybrid)* | **50.0 / 63.4** | **86.3 / 75.3** | 62.0 / 73.2 | 96.3 / 92.7 | **48** | 86 | 25 (29.1%) | 4 (4.7%) | 57 (66.3%) |
| **`lightrag_naive`** | 48.7 / **64.1** | 84.3 / 71.3 | **64.7 / 74.1** | **98.3 / 96.7** | **48** | **82** | **20 (24.4%)** | 4 (4.9%) | 58 (70.7%) |
| `lightrag_local` | 46.0 / 59.9 | 79.0 / 63.3 | 61.3 / 71.9 | 96.3 / 92.7 | 66 | 94 | 35 (37.2%) | 8 (8.5%) | 51 (54.3%) |
| `lightrag_global` | 41.3 / 49.3 | 65.0 / 52.0 | 22.0 / 24.4 | 33.0 / 18.0 | 195 | 185 | 55 (29.7%) | 110 (59.5%) | 20 (10.8%) |

### 5.4. Các phát hiện chính từ dữ liệu thực nghiệm
1. **`lightrag` (`hybrid`) dẫn đầu nhóm suy luận `bridge` về Exact Match (`50.0%`)**:
   - Trên 150 câu `bridge`, `lightrag` (`hybrid`) đạt **`EM = 50.0%`** (đồng hạng #1 toàn bảng với `hybrid` RRF+Rerank, vượt `dense` `46.0%`, `raptor` `47.3%`, `sgrag` `48.0%`), nhờ kéo thêm `~9.1` quan hệ và `~3.1` thực thể từ đồ thị tri thức giúp nối bước nhảy thực thể (tăng `bridge EvidAll` lên `75.3%` so với `71.3%` của `lightrag_naive`).
2. **`lightrag_naive` vượt nhẹ `lightrag` (`hybrid`) về điểm tổng thể (`56.7% EM / 69.1% F1` vs `56.0% / 68.3%`)**:
   - Hai biến thể có độ phủ bằng chứng trung bình bằng nhau (`EvidRec = 91.3%`, `EvidAll = 84.0%`, `n_incomplete = 48`), nhưng tập câu đúng bổ trợ nhau (`240` câu cùng đủ, `12` câu chỉ `hybrid` đủ và `12` câu chỉ `naive` đủ).
   - Ở khâu sinh câu trả lời, `lightrag_naive` ít sai hơn (`82` vs `86` câu `F1 < 0.5`), ít trả lời `"unknown"` hơn (`37` vs `45` câu) và đạt trội hơn trên câu `comparison` (`64.7% EM / 74.1% F1` vs `62.0% / 73.2%`), vì ngữ cảnh gọn hơn (`1,374.4` vs `1,978.9` tokens), không bị mô tả thực thể/quan hệ phụ làm loãng câu trả lời ngắn kiểu Wikipedia (`max_tokens = 64`), đồng thời truy vấn nhanh hơn **~412 lần** (`7.3 ms` vs `3,009.9 ms`).
3. **Nút thắt ở khâu sinh & ngân sách token (`generation_or_hallucination` chiếm `66.3–70.7%` tổng số lỗi)**:
   - Ngay cả khi đã truy hồi đủ cả 2 tài liệu vàng, `lightrag` vẫn gặp `57/86` lỗi sinh câu trả lời (VD `5a8db348554299068b959dc2`: đủ `"Love Incredible"` và `"Interscope Records"` nhưng đoán `"Universal Music Group"` thay vì `"Vivendi S.A."`, hoặc nhiều ca trả lời `"unknown"` vì thông tin nối bước nằm sâu ở cuối cửa sổ `2.000` token).
   - Ngoài ra có `4` câu của `lightrag` (`hybrid`) mà tài liệu vàng nằm trong top-20 nhưng bị cắt khi đóng gói chung chunks + entities + relations vào ngân sách `2.000` tokens.
4. **Suy giảm của `lightrag_local` (`53.7% / 65.9%`) và `lightrag_global` (`31.7% / 36.8%`)**:
   - `lightrag_local` giữ tốt ở `comparison` (`61.3% EM / 71.9% F1`), nhưng hụt ở `bridge` (`46.0% / 59.9%`) do chỉ dùng từ khóa thực thể cấp thấp.
   - `lightrag_global` chỉ dùng từ khóa cấp cao để tra quan hệ tổng quát nên sai lệch mạnh trên truy vấn thực thể cụ thể (`195/300` câu thiếu bằng chứng, `110` ca lỗi `wrong_distractor`, `163` lần trả lời `"unknown"`, đặc biệt trên `comparison` chỉ đạt `22.0% EM / 24.4% F1`).
5. **Tổng kết ưu — nhược điểm & Khuyến nghị lựa chọn**:
   - **Ưu điểm**: Đồ thị thực thể-quan hệ của `lightrag` (`hybrid`) phát huy rõ rệt ở **suy luận đa bước `bridge`** (`50.0%` EM) và **hỏi đáp tổng hợp khái quát** (thắng `dense` lẫn `lightrag_naive` ở `Overall` trên UltraDomain).
   - **Hạn chế**: Trên tập câu hỏi Wikipedia thực thể ngắn (HotpotQA), `lightrag` (`56.0% / 68.3%`) chưa vượt qua `hybrid` RRF+Rerank (`59.3% / 71.7%`), `sgrag` (`56.7% / 69.3%`), `raptor` (`57.0% / 68.8%`) hay chính biến thể vector phẳng cùng chỉ mục `lightrag_naive` (`56.7% / 69.1%`), trong khi tốn chi phí index đồ thị lớn (`150` LLM calls, `408.6 MB`) và độ trễ truy vấn `~3.0s`/câu. Vì vậy, nên dùng `lightrag` (`hybrid`) cho kho tài liệu dài/tổng hợp chủ đề rộng, còn với câu hỏi thực thể ngắn trên cùng index nên dùng `lightrag_naive` (`7.3 ms`) hoặc `hybrid` + Reranker.

---

## 6. Thực nghiệm (B2) — Tái lập trên UltraDomain & Chấm cặp Win-rate (`n = 40`)

Xem bảng đầy đủ và file chấm cặp tại [`results/repro_lightrag_ud/summary.md`](../results/repro_lightrag_ud/summary.md), [`results/repro_lightrag_ud/judge_lightrag_vs_dense.json`](../results/repro_lightrag_ud/judge_lightrag_vs_dense.json) và [`results/repro_lightrag_ud/judge_lightrag_vs_lightrag_naive.json`](../results/repro_lightrag_ud/judge_lightrag_vs_lightrag_naive.json).

### 6.1. Thiết lập mô hình & chi phí lập chỉ mục
- **Kho dữ liệu**: UltraDomain `cs.jsonl` (`121` đoạn tài liệu, `~150k` tokens, `40` câu hỏi mức khái quát cho `2` người dùng × `4` tác vụ × `5` câu).
- **Mô hình**: `index_llm` & `llm` sinh câu trả lời dùng `gemini-3.1-flash-lite` (`thinking_level = minimal`); `judge` dùng model khác là `gemini-3-flash-preview` (`thinking_level = minimal`, chấm đảo chiều A/B 2 lượt/câu).
- **Chi phí lập chỉ mục & độ trễ**:
  - `dense`: `13.6s`, `0` LLM call, `1.1 MB`, retrieval `17.9 ms` (p50), generation `5,485.1 ms` (p50).
  - `lightrag` (`hybrid`): `679.7s`, `278` LLM calls (`642,808` in / `103,564` out tokens), `24.7 MB`, retrieval `1,118.0 ms` (p50), generation `1,845.1 ms` (p50).
  - `lightrag_naive` (`share_index_from: lightrag`): `0.1s`, `0` LLM call thêm, `0.0 MB`, retrieval `12.8 ms` (p50), generation `3,451.7 ms` (p50).

### 6.2. Kết quả Win-rate (`LLM-as-a-Judge`: `gemini-3-flash-preview`)

| Cặp so sánh (A vs B) | Comprehensiveness (A/B) | Diversity (A/B) | Empowerment (A/B) | Overall (A/B) |
|---|---:|---:|---:|---:|
| **`lightrag` vs `dense`** | **53.2% / 46.8%** *(79)* | **55.1% / 44.9%** *(78)* | 49.4% / 50.6% *(79)* | **53.2% / 46.8%** *(79)* |
| **`lightrag` vs `lightrag_naive`** | 50.0% / 50.0% *(56)* | 46.2% / 53.8% *(52)* | 48.3% / 51.7% *(58)* | **53.4% / 46.6%** *(58)* |

*(Số trong ngoặc là tổng số phiếu phân thắng-bại `n_votes` trên tối đa 80 lượt chấm; phần chênh lệch là các phiếu hòa `Tie`.)*

### 6.3. Nhận xét nhanh
- Trên các câu hỏi khái quát của UltraDomain, **`lightrag` (`hybrid`) thắng `dense` ở cả `Comprehensiveness` (`53.2%`), `Diversity` (`55.1%`) và `Overall` (`53.2%`)**, nhờ đồ thị thực thể-quan hệ tổng hợp được nhiều khía cạnh đa dạng thay vì bám cục bộ vào 5 chunk gần nhất.
- Khi đối chiếu nội bộ giữa `lightrag` (`hybrid`) và `lightrag_naive` trên tập `~150k` tokens: có nhiều câu hỏi cùng chủ đề hai phương pháp cho câu trả lời tương đương (nên tỷ lệ phiếu hòa `Tie` cao, chỉ `52–58` phiếu phân định rõ), nhưng ở tiêu chí tổng thể **`Overall`**, `lightrag` vẫn nhỉnh hơn (`53.4%` vs `46.6%`).

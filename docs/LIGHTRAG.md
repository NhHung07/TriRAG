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

1. **Đánh giá retrieval trên HotpotQA** ([`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml)):
   ```bash
   .venv/bin/python scripts/prepare_data.py --config configs/hotpot_common.yaml
   .venv/bin/python scripts/run_eval.py --config configs/hotpot_common.yaml --methods lightrag,lightrag_local,lightrag_global,lightrag_naive --retrieval-only
   ```
   *(Để chạy thêm bước sinh câu trả lời `EM`/`F1` tái sử dụng ngữ cảnh đã lưu trong `results/hotpot_common/lightrag*.jsonl`, bỏ cờ `--retrieval-only`.)*

2. **Tái lập trên UltraDomain (cần generator + LLM-as-a-Judge, không có `gold_doc_ids`)** ([`configs/repro_lightrag_ud.yaml`](../configs/repro_lightrag_ud.yaml)):
   ```bash
   .venv/bin/python scripts/prepare_data.py --config configs/repro_lightrag_ud.yaml
   .venv/bin/python scripts/run_eval.py --config configs/repro_lightrag_ud.yaml --methods dense,lightrag,lightrag_naive --judge-pair lightrag,dense
   ```

---

## 5. Kết quả thực nghiệm Retrieval & Phân tích chuyên sâu (HotpotQA, `n = 300`)

Xem bảng đầy đủ các phương pháp tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md) và các mẫu lỗi tại [`results/hotpot_common/error_analysis.md`](../results/hotpot_common/error_analysis.md).

### 5.1. Thiết lập lập chỉ mục & truy hồi
- **Kho dữ liệu**: HotpotQA `dev` (`distractor`), `300` câu hỏi (`150 bridge` + `150 comparison`), `2.956` đoạn tài liệu Wikipedia.
- **Mô hình**: Embedding cục bộ `BAAI/bge-m3` (`max_seq_length = 512`), `index_llm = gemini-3.5-flash-lite` (`max_async = 2`, `embedding_max_async = 2`), `context_token_budget = 2000`.
- **Chi phí lập chỉ mục (`lightrag`)**: `617.2s`, `150` lời gọi LLM (`280,729` input tokens, `84,407` output tokens), dung lượng `408.6 MB`. Ba chế độ `lightrag_local`, `lightrag_global`, `lightrag_naive` dùng chung chỉ mục (`0` LLM call thêm, `0.0 MB` đĩa riêng, `3.4–3.9s` khởi tạo).

### 5.2. So sánh các biến thể LightRAG và đối chiếu toàn bộ hệ thống (`--retrieval-only`)

| method | n | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 300 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 |
| `dense` | 300 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 |
| **`hybrid`** *(+ rerank)* | **300** | **95.2** | **90.3** | **95.2** | **90.3** | **98.8** | **95.2** | 624.5 | 1,245.8 |
| **`lightrag`** *(hybrid)* | **300** | **91.3** | **84.0** | 87.5 | 77.0 | 94.7 | 86.9 | 1,978.9 | 3,009.9 |
| **`lightrag_naive`** | **300** | **91.3** | **84.0** | **88.3** | **78.7** | **95.0** | **88.7** | **1,374.4** | **7.3** |
| `lightrag_local` | 300 | 87.7 | 78.0 | 85.2 | 73.3 | 94.3 | 85.8 | 1,972.3 | 225.1 |
| `lightrag_global` | 300 | 49.0 | 35.0 | 46.7 | 30.7 | 59.9 | 48.6 | 1,982.2 | 236.7 |
| `raptor` *(collapsed)* | 300 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | 1.3 |
| `sgrag` | 300 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 |

### 5.3. Phân tích theo loại câu hỏi (`bridge` vs `comparison`) & Phân bố lỗi truy hồi

| method | bridge EvidRec / EvidAll | comp EvidRec / EvidAll | n_incomplete (`EvidAll < 1`) | missing_evidence | constraint_or_hop_omission | wrong_distractor |
|---|---:|---:|---:|---:|---:|---:|
| `lightrag` *(hybrid)* | **86.3 / 75.3** | 96.3 / 92.7 | **48** | 0 (0.0%) | **44 (91.7%)** | **4 (8.3%)** |
| `lightrag_naive` | 84.3 / 71.3 | **98.3 / 96.7** | **48** | 0 (0.0%) | **44 (91.7%)** | **4 (8.3%)** |
| `lightrag_local` | 79.0 / 63.3 | 96.3 / 92.7 | 66 | 0 (0.0%) | 58 (87.9%) | 8 (12.1%) |
| `lightrag_global` | 65.0 / 52.0 | 33.0 / 18.0 | 195 | 0 (0.0%) | 84 (43.1%) | 111 (56.9%) |

### 5.4. Các phát hiện chính từ dữ liệu thực nghiệm
1. **Tính bổ trợ giữa `lightrag` (`hybrid`) và `lightrag_naive`**:
   - Cả hai cùng đạt `EvidRecall = 91.3%` và `EvidAll = 84.0%` (`252/300` câu đủ bằng chứng, `48` câu thiếu), nhưng tập câu làm đúng có phần bổ trợ nhau: `240` câu cùng đúng, **`12` câu chỉ `lightrag` (`hybrid`) làm đúng**, và **`12` câu chỉ `lightrag_naive` làm đúng** (`36` câu cùng thiếu).
   - Ở nhóm câu hỏi suy luận 2 bước **`bridge`**, `lightrag` (`hybrid`) vượt `lightrag_naive` rõ rệt (`EvidAll = 75.3%` vs `71.3%`) nhờ kéo thêm `~9.1` quan hệ và `~3.1` thực thể từ đồ thị tri thức (VD câu `5ab870ee5542990e739ec8f6` nối *"A Wind in the Door"* sang *"Time Quintet"*, hay `5addffff5542992200553bdd` nối *"Jimmy Bryant"* sang *"West Side Story"*).
   - Ngược lại, ở nhóm **`comparison`** (nhắc rõ tên 2 thực thể cần so sánh), `lightrag_naive` đạt `EvidAll = 96.7%` (cao hơn `hybrid` `92.7%`), `MRR` (`95.0%` vs `94.7%`), `nDCG@10` (`88.7%` vs `86.9%`), tiết kiệm token (`1,374.4` vs `1,978.9`) và nhanh hơn ~410 lần lúc truy vấn (`7.3 ms` vs `3,009.9 ms`) vì không phải gọi LLM tách từ khóa cho mỗi câu hỏi.
2. **Ảnh hưởng của ngân sách `2000` tokens đối với ngữ cảnh đồ thị**:
   - Do `lightrag` (`hybrid`) nạp trung bình `10.0` chunk + `9.1` quan hệ + `3.1` thực thể (xấp xỉ `1,978.9` tokens), có **`4` câu hỏi** tài liệu vàng nằm trong `ranked_doc_ids` top-20 nhưng bị cắt khỏi `context_doc_ids` khi đóng gói theo ngân sách `2000` tokens (trong khi `lightrag_naive` chỉ dùng chunks nên có `0` câu bị cắt bởi budget).
3. **Suy giảm của `lightrag_local` (`78.0%` EvidAll) và `lightrag_global` (`35.0%` EvidAll)**:
   - `lightrag_local` giữ vững chất lượng ở `comparison` (`92.7%` `EvidAll`), nhưng tụt ở `bridge` (`63.3%` `EvidAll`, `55` câu lỗi nằm ở nhóm `bridge`) do chỉ dựa vào từ khóa thực thể cấp thấp nên dễ mất bước nhảy thứ hai nếu thực thể đích chưa xuất hiện trực tiếp trong câu hỏi.
   - `lightrag_global` chỉ dùng từ khóa cấp cao để tra quan hệ tổng quát toàn kho nên sai lệch mạnh trên câu hỏi tra cứu thực thể cụ thể (`195/300` câu thiếu bằng chứng, `111` ca `wrong_distractor`), đặc biệt trên nhóm `comparison` chỉ đạt `18.0%` `EvidAll` (VD `5a79bed05542994bb9457053` so sánh tuổi 2 nghệ sĩ *"Dan Bejar"* và *"Makoto Koshinaka"* nhưng ngữ cảnh trả về toàn chủ đề giải trí không liên quan).
4. **Tổng kết ưu — nhược điểm & Khuyến nghị khi chỉ xét Retrieval**:
   - **Ưu điểm**: Đồ thị quan hệ của `lightrag` (`hybrid`) giúp cải thiện suy luận bắc cầu `bridge` so với vector thuần trên cùng chunking lớn (`75.3%` vs `71.3%` `EvidAll`), và phù hợp cho bài toán tổng hợp đa tài liệu nhiều quan hệ chéo (như UltraDomain).
   - **Hạn chế**: Trên tập câu hỏi Wikipedia thực thể ngắn như HotpotQA, độ phủ retrieval của `lightrag` (`91.3%` / `84.0%`) vẫn đứng sau **`hybrid` (BM25 + Dense `bge-m3` + `bge-reranker-v2-m3`: `95.2%` / `90.3%`)**, **`raptor` (`93.0%` / `86.3%`)** và **`sgrag` (`92.8%` / `87.3%`)**, đồng thời tốn `150` lượt LLM index (`408.6 MB`) và độ trễ truy vấn `~3s` mỗi câu (khi tách từ khóa bằng LLM). Nếu ưu tiên tốc độ và ngân sách token khi dùng chung index LightRAG trên văn bản ngắn, `lightrag_naive` đạt chất lượng xếp hạng tương đương/nhỉnh hơn `hybrid` ở mức `7.3 ms`.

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

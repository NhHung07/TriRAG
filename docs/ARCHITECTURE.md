# Kiến trúc Hệ thống, Pipeline Thực nghiệm & Demo Streamlit (`TriRAG`)

> Tài liệu kỹ thuật mô tả thiết kế mô-đun hoá trong [`src/trirag/`](../src/trirag), các kịch bản CLI trong [`scripts/`](../scripts), hệ thống cache & xoay vòng API, và giao diện tương tác [`app/streamlit_app.py`](../app/streamlit_app.py).

---

## 1. Kiến trúc tổng thể & Luồng dữ liệu thống nhất

Mọi phương pháp truy hồi trong TriRAG tuân thủ đúng một giao ước duy nhất: **nhận danh sách `Document` khi lập chỉ mục, trả về `RetrievalResult` gồm các `RetrievedItem` kèm `source_doc_ids` khi truy vấn**, rồi đi qua cùng bộ đóng gói ngữ cảnh `pack_context()` (cố định `context_token_budget = 2000` tokens) và cùng `Generator` để bảo đảm công bằng tuyệt đối khi đánh giá.

```mermaid
flowchart LR
    RAW["Dữ liệu thô<br/>HotpotQA / QASPER / UltraDomain / ERQA / vi_docs"] --> PREP["data/io.py<br/>Chuẩn hoá Dataset JSONL"]
    PREP --> RUNNER["eval/runner.py<br/>ExperimentRunner"]
    EMB["embeddings.py<br/>bge-m3 + Cache SQLite"] --> RUNNER
    LLM["llm/gemini.py & openai_compat.py<br/>CachedLLM + Multi-Key Rate Limit"] --> RUNNER
    RUNNER --> RET["retrievers/registry.py<br/>bm25 | dense | hybrid | ircot | raptor | lightrag | sgrag"]
    RET --> PACK["generation/generator.py<br/>pack_context (budget = 2000 tokens)"]
    PACK --> GEN["generation/generator.py<br/>Generator + Prompt chuẩn"]
    LLM --> GEN
    GEN --> RES["results/<exp>/<method>.jsonl"]
    RES --> EVAL["make_tables.py + error_sample.py + LLM Judge"]
    RET --> UI["app/streamlit_app.py<br/>Chatbot 3 Tab & So sánh song song"]
```

---

## 2. Cấu trúc các mô-đun cốt lõi (`src/trirag/`)

| Gói / File | Vai trò chính | Thành phần tiêu biểu |
|---|---|---|
| [`config.py`](../src/trirag/config.py) & [`utils.py`](../src/trirag/utils.py) | Nạp cấu hình YAML, giải quyết đường dẫn tương đối theo `PROJECT_ROOT`, đọc/ghi JSON/JSONL | `load_config()`, `resolve_cli_config()`, `load_env()`, `clean_text()` |
| [`data/`](../src/trirag/data) | Schema chuẩn & 5 bộ nạp dữ liệu + chia chunk theo số token | `Document`, `QAExample`, `Dataset` ([schema.py](../src/trirag/data/schema.py)); loaders cho `hotpotqa`, `qasper`, `ultradomain`, `erqa`, `vi_docs`; `split_document()` ([chunking.py](../src/trirag/data/chunking.py)) |
| [`embeddings.py`](../src/trirag/embeddings.py) | Mã hoá vector `BAAI/bge-m3` có cache SQLite theo `(model, dim, is_query, sha256(text))` + `HashEmbedder` offline cho pytest | `Embedder`, `HashEmbedder`, `make_embedder()` |
| [`llm/`](../src/trirag/llm) | Giao tiếp Gemini & OpenAI-compat, cache SQLite, đếm token, token-bucket RPM, xoay vòng nhiều key | `CachedLLM`, `UsageTracker`, `SQLiteCache` ([base.py](../src/trirag/llm/base.py)); `GeminiBackend`, `collect_gemini_keys()`, `QuotaExhaustedError` ([gemini.py](../src/trirag/llm/gemini.py)); `FakeBackend` ([fake.py](../src/trirag/llm/fake.py)) |
| [`retrievers/`](../src/trirag/retrievers) | Giao diện `Retriever` chuẩn, quản lý marker `DONE`, thống kê `index_stats.json`, hỗ trợ `share_index_from` | `bm25.py`, `dense.py`, `hybrid.py`, `ircot.py`, `raptor_adapter.py`, `lightrag_adapter.py`, `sgrag_lite.py`, `registry.py` |
| [`generation/`](../src/trirag/generation) | Đóng gói ngữ cảnh tôn trọng ngân sách token, bộ prompt chuẩn (`qa_short`, `qa_paragraph`, `qa_long`, `vi_cited`) | `pack_context()`, `PackedContext`, `Generator` ([generator.py](../src/trirag/generation/generator.py)); `PROMPTS` ([prompts.py](../src/trirag/generation/prompts.py)) |
| [`eval/`](../src/trirag/eval) | Tính độ đo truy hồi/trả lời, chấm cặp đảo thứ tự LLM-Judge, điều phối chạy & khử trùng kết quả | `answer_metrics()`, `retrieval_metrics()` ([metrics.py](../src/trirag/eval/metrics.py)); `judge_pair()`, `win_rates()` ([judge.py](../src/trirag/eval/judge.py)); `ExperimentRunner` ([runner.py](../src/trirag/eval/runner.py)); `summary_tables()` ([summary.py](../src/trirag/eval/summary.py)) |

### 2.1. Phân loại các phần tử `RetrievedItem` & Quy tắc `chunk_ranked`
- Mỗi `RetrievedItem` mang nhãn `kind` thuộc một trong 5 loại: `"chunk"` (đoạn gốc), `"summary"` (nút tóm tắt RAPTOR), `"relation"` (quan hệ KG LightRAG), `"entity"` (thực thể KG LightRAG), `"path"` (đồ thị con sao-cầu SG-RAG).
- **Cơ chế `chunk_ranked` (`Retriever.chunk_ranked`)**:
  - `bm25`, `dense`, `hybrid`, `raptor` đặt `chunk_ranked = True`: cắt `res.items[:top_k]` trước khi đóng gói vào `pack_context(items, budget)`.
  - `lightrag` (`hybrid`/`local`/`global`/`naive`) và `sgrag` đặt `chunk_ranked = False`: truyền toàn bộ danh sách kết quả kết hợp (chunks + entities/relations hoặc star paths + chunks) để `pack_context()` tự điền tối đa tới giới hạn `context_token_budget = 2000` tokens mà không bị cắt mất các khối đồ thị đi kèm.

---

## 3. Cơ chế Cache, Chia sẻ Chỉ mục & Phục hồi (`Resume`)

1. **Cache LLM & Embedding SQLite (`.cache/`)**:
   - Mọi lời gọi LLM qua `CachedLLM` được lưu theo khóa SHA-256 của `(model, system, prompt, temperature, max_tokens, thinking_level, thinking_budget)` giúp tái sử dụng miễn phí khi chạy lại hoặc chấm lại.
   - `Embedder` lưu vector đã chuẩn hoá L2 vào SQLite để các phương pháp dùng chung `BAAI/bge-m3` (`dense`, `hybrid`, `raptor`, `lightrag`, `sgrag`) không phải tính lại embedding cho cùng đoạn văn bản.
2. **Xoay vòng nhiều API Key & Bảo vệ Quota (`collect_gemini_keys`)**:
   - Đọc mọi biến `GEMINI_API_KEY` và `GEMINI_API_KEY_1..N` trong `.env`. Mỗi key duy trì token-bucket RPM riêng; nếu gặp HTTP `429` theo phút sẽ tạm nghỉ (`cooldown_429 = 62s`) và xoay sang key khác; nếu xác định hết quota ngày 3 lần liên tiếp sẽ ném `QuotaExhaustedError` để dừng an toàn trước khi hỏng dữ liệu.
3. **Chia sẻ chỉ mục qua `share_index_from`**:
   - Khai báo `share_index_from: lightrag` hoặc `share_index_from: raptor` cho phép các biến thể ablation (`lightrag_local/global/naive`, `raptor_traversal/hybrid`) nạp lại đồ thị/cây đã dựng ở `indexes/<exp>/<base>/`, giảm chi phí LLM index về **`0`** và dung lượng đĩa riêng về **`0.0 MB`**.
4. **Quy trình 2 bước & Resume an toàn trong `ExperimentRunner`**:
   - Tách biệt được khâu truy hồi (`--retrieval-only`) và khâu sinh (`run_eval.py` không cờ): nếu file `<method>.jsonl` đã chứa `context` và `retrieval_metrics`, `ExperimentRunner` **nạp trực tiếp ngữ cảnh đã lưu và bỏ qua bước tải GPU/retriever**, chỉ chạy bước `Generator` còn thiếu rồi ghi đè file sạch đã khử trùng theo `qid`.

---

## 4. Pipeline CLI & Hướng dẫn mở rộng phương pháp mới

| Lệnh CLI | Mục đích | Đầu ra chính |
|---|---|---|
| `.venv/bin/python scripts/prepare_data.py --config <yaml>` | Tải dữ liệu thô (nếu thiếu), cắt chunk & chuẩn hoá | `data/processed/<exp>/{examples.jsonl, meta.json, *.jsonl}` |
| `.venv/bin/python scripts/build_index.py --config <yaml> [--methods ...] [--rebuild]` | Dựng chỉ mục & ghi thống kê chi phí độc lập | `indexes/<exp>/<method>/<corpus_id>/{DONE, index_stats.json, ...}` |
| `.venv/bin/python scripts/run_eval.py --config <yaml> [--methods ...] [--limit N] [--retrieval-only] [--judge-pair a,b]` | Chạy đánh giá (tự resume theo QID) + chấm cặp LLM-judge | `results/<exp>/<method>.jsonl`, `run_meta.json`, `judge_*.json` |
| `.venv/bin/python scripts/make_tables.py --config <yaml> [--group-by type]` | Xuất bảng tổng hợp chất lượng, chi phí, phân tách nhóm & Judge Win-rate | `results/<exp>/summary.md` & `results/<exp>/summary.tex` |
| `.venv/bin/python scripts/error_sample.py --config <yaml> [--sample-size 20]` | Thống kê phân bố 4 nhóm lỗi & trích mẫu định tính | `results/<exp>/error_analysis.md` |

**Thêm một Retriever mới trong 3 bước:**
1. Tạo lớp kế thừa `Retriever` trong `src/trirag/retrievers/`, cài đặt `_build(docs, index_dir)`, `_load(index_dir)` và `_retrieve(query, top_k)`.
2. Đăng ký tên `type` mới trong [`_registry()`](../src/trirag/retrievers/registry.py).
3. Khai báo phương pháp đó dưới mục `methods:` trong file cấu hình YAML tại [`configs/`](../configs).

---

## 5. Giao diện Demo Streamlit ([`app/streamlit_app.py`](../app/streamlit_app.py))

Ứng dụng Streamlit được tối ưu cho cả trình diễn tiếng Việt (`demo_vi`) lẫn kiểm tra trực quan các bộ benchmark (`hotpot_common`, `repro_raptor_qasper`, `repro_lightrag_ud`, `repro_sgrag_erqa`):

- **3 Tab chức năng**:
  1. **Hỏi đáp & Trích dẫn nguồn**: Chọn câu hỏi mẫu (tự đồng bộ `corpus_id` trên QASPER đa bài báo) hoặc tự nhập câu hỏi; hiển thị độ trễ truy hồi/sinh, thẻ câu trả lời tô nổi bật trích dẫn `[1]`, `[2]`, thẻ đối chiếu đáp án chuẩn (`Evidence Recall`, `All-Evidence`, `EM`, `Token F1`, huy hiệu `⭐ Khớp bằng chứng vàng`) và từng đoạn nguồn kèm loại (`chunk`, `summary`, `relation`, `entity`, `path`).
  2. **So sánh trực tiếp 2 phương pháp**: Chạy song song nhánh A và nhánh B trên cùng câu hỏi và kho tài liệu; tóm tắt độ chênh lệch độ trễ, số nguồn trùng nhau và chênh lệch `Evidence Recall`.
  3. **Bảng kết quả thực nghiệm**: Tự đọc `results/<exp>/summary.md` và `error_analysis.md` (kèm tuỳ chọn chuyển sang tính trực tiếp từ `.jsonl` cục bộ), hiển thị 4 thẻ KPI, biểu đồ cột ngang `matplotlib` (Retrieval/F1 hoặc Judge Win-rate cho UltraDomain) và phân tích lỗi chi tiết.
- **Quản lý chỉ mục & tài liệu tiếng Việt**:
  - Cache retriever trên RAM qua `@st.cache_resource` (`get_cached_retriever`), hiển thị trạng thái chỉ mục trên đĩa (`✅` đã dựng · `⚡` tự dựng khi chạy).
  - Hỗ trợ tải thêm file `.pdf` / `.md` / `.txt` ngay trên thanh bên cho `demo_vi`, tự động cắt chunk lại, xoá thư mục chỉ mục cũ (`shutil.rmtree`) và xoá cache để lập chỉ mục mới sạch hoàn toàn.

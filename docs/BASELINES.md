# Baselines — So sánh Retrieval Only trên HotpotQA

> Phần baseline của TriRAG gồm BM25, Dense và Hybrid BGE. Tài liệu trình bày theo bố cục tài liệu RAPTOR của nhánh `trinhquang`, sử dụng kết quả truy hồi trên cùng 300 câu HotpotQA và kho 2.956 tài liệu.

## 1. Tổng quan phương pháp và luồng xử lý

Ba baseline đại diện cho truy hồi từ khóa, truy hồi ngữ nghĩa và kết hợp hai nguồn ứng viên với reranker. Chúng dùng chung giao diện `Retriever`, trả về tài liệu kèm ID nguồn để đánh giá với `gold_doc_ids`.

| Phương pháp | Lập chỉ mục và truy hồi | Tham số chính |
|---|---|---|
| **BM25** | Chuyển `title + text` thành chữ thường, tách token bằng biểu thức `\w+`, tính điểm Okapi BM25 | `k1 = 1.5`, `b = 0.75` |
| **Dense** | Mã hóa `title + text` bằng BGE-M3 thành vector 1.024 chiều, chuẩn hóa L2 và tìm kiếm cosine bằng NumPy | `BAAI/bge-m3`, `max_seq_length = 512` |
| **Hybrid BGE** | Lấy 30 ứng viên từ BM25 và 30 từ Dense, hợp nhất theo RRF, xếp hạng lại 20 ứng viên bằng Cross-Encoder | `rrf_k = 60`, trọng số `[1.0, 1.2]`, `BAAI/bge-reranker-v2-m3` |

RRF là bước hợp nhất bên trong Hybrid. Danh sách cuối cùng được sắp xếp theo điểm của BGE reranker. Cross-Encoder đọc đồng thời câu hỏi và từng tài liệu để tính điểm liên quan, với độ dài đầu vào tối đa 512 token trong cài đặt hiện tại.

Luồng đánh giá cho mỗi câu hỏi diễn ra tuần tự.

1. Tìm kiếm trên toàn bộ kho 2.956 tài liệu.
2. Trả về 10 tài liệu theo thứ tự điểm để tính metric tại `k = 2, 5, 10`.
3. Đóng gói 5 tài liệu đầu vào ngân sách tối đa 2.000 token để tính độ phủ bằng chứng của context.
4. Đối chiếu ID tài liệu với nhãn HotpotQA. Chế độ `--retrieval-only` kết thúc tại đây.

Cả ba baseline chạy bằng mô hình local, có **0 lượt gọi Gemini** trong lập chỉ mục và đánh giá truy hồi.

## 2. Mã nguồn kế thừa và phần tích hợp

| Thành phần | Thư viện hoặc mô hình sử dụng | Mã tích hợp trong TriRAG |
|---|---|---|
| Okapi BM25 | `rank-bm25` | [bm25.py](../src/trirag/retrievers/bm25.py) chứa tokenizer, lưu/nạp chỉ mục và xếp hạng tài liệu |
| Dense retrieval | `sentence-transformers`, `BAAI/bge-m3`, NumPy | [embeddings.py](../src/trirag/embeddings.py) quản lý embedding/cache, [dense.py](../src/trirag/retrievers/dense.py) tìm kiếm cosine |
| Hybrid và reranker | `CrossEncoder`, `BAAI/bge-reranker-v2-m3` | [hybrid.py](../src/trirag/retrievers/hybrid.py) hợp nhất RRF và xếp hạng lại |
| Kho dữ liệu | HotpotQA Dev Distractor | [hotpotqa.py](../src/trirag/data/hotpotqa.py) lấy mẫu, tạo kho chung, khử trùng theo tiêu đề và ánh xạ bằng chứng |
| Đánh giá | Metric theo ID tài liệu nguồn | [runner.py](../src/trirag/eval/runner.py), [metrics.py](../src/trirag/eval/metrics.py), [summary.py](../src/trirag/eval/summary.py) |
| Cấu hình và kiểm thử | YAML, pytest | [hotpot_baseline.yaml](../configs/hotpot_baseline.yaml), [test_baseline_variants.py](../tests/test_baseline_variants.py) |

BM25, Dense và phần lớn Hybrid đã có trong pipeline `nhathung`. Phần bổ sung Hybrid xử lý pool ứng viên rỗng và chuẩn hóa đầu ra điểm reranker về vector một chiều, kèm kiểm thử thứ tự xếp hạng sau khi nạp lại chỉ mục.

## 3. Dữ liệu, thiết lập và độ đo

### 3.1. Tổ chức kho dữ liệu

Nguồn đầu vào là `hotpot_dev_distractor_v1.json` gồm 7.405 câu hỏi. Loader lấy 300 câu bằng seed 42, cân bằng 150 câu `bridge` và 150 câu `comparison`. Kho truy hồi là hợp các đoạn context của 300 câu, khử trùng theo tiêu đề, thu được **2.956 tài liệu**. Mỗi tài liệu là một đoạn Wikipedia, có `doc_id` bằng tiêu đề và `text` được ghép từ các câu gốc.

Mọi câu hỏi tìm kiếm trên cùng kho chung. Tài liệu vàng lấy từ tiêu đề trong `supporting_facts`. Các metric bên dưới được tính ở **cấp tài liệu**. Việc tìm được tài liệu vàng chưa bảo đảm câu bằng chứng cần thiết còn nguyên trong context sau khi cắt token.

Đây là mẫu đánh giá từ tập dev của HotpotQA. Các retriever dùng trọng số có sẵn, không huấn luyện trên đáp án của 300 câu này. Nếu dùng kết quả để chọn tham số, cần một tập QID độc lập cho đánh giá cuối. Kho đang xét cũng chưa bao phủ toàn bộ Wikipedia hoặc toàn bộ các split HotpotQA.

### 3.2. Cấu hình thực nghiệm

| Thuộc tính | Giá trị của lượt đo |
|---|---|
| Ngày chạy và commit | 15/12/2026, `b4ac588` |
| Phần cứng | NVIDIA RTX A4000 Laptop GPU, Windows 10 |
| Môi trường | Python 3.11.15, PyTorch 2.15.0+cu132 |
| Embedding | `BAAI/bge-m3`, 1.024 chiều, batch 32, tối đa 512 token |
| Reranker | `BAAI/bge-reranker-v2-m3`, tối đa 512 token cho cặp đầu vào |
| Kho dữ liệu | 300 câu hỏi, 2.956 tài liệu, seed 42 |
| Độ sâu truy hồi | `retrieve_k = 10` |
| Context | `top_k = 5`, ngân sách 2.000 token |
| Phạm vi | Retrieval Only, không sinh đáp án và không dùng LLM-judge |

### 3.3. Cách đọc metric

| Metric | Ý nghĩa |
|---|---|
| **Recall@k** | Tỷ lệ tài liệu vàng được tìm thấy trong top k, lấy trung bình qua các câu hỏi |
| **All Recall@k** | Tỷ lệ câu hỏi có đủ tất cả tài liệu vàng trong top k |
| **MRR** | Trung bình nghịch đảo thứ hạng của tài liệu vàng đầu tiên trong danh sách 10 tài liệu trả về |
| **nDCG@k** | Chất lượng thứ tự xếp hạng, giảm trọng số cho tài liệu vàng ở vị trí thấp, chuẩn hóa bằng IDCG@k |
| **Evidence Recall / Evidence All** | Độ phủ tài liệu vàng trong context đã đóng gói, lần lượt tính theo tài liệu và theo câu hỏi |

All Recall@5 là chỉ số được nhấn mạnh vì câu hỏi nhiều bước cần đủ bằng chứng trong số tài liệu được đưa vào context. MRR giúp đánh giá vị trí bằng chứng đầu tiên nhưng không phản ánh việc tìm đủ các bước suy luận. IDCG@k đã nằm trong công thức nDCG@k.

## 4. Kết quả Retrieval Only trên 300 câu

Tất cả metric chất lượng dùng đơn vị %. Mỗi phương pháp có đủ 300 QID giống nhau. Giá trị in đậm là tốt nhất trong ba baseline.

### 4.1. Chất lượng xếp hạng và độ phủ

| Metric | BM25 | Dense | Hybrid BGE |
|---|---:|---:|---:|
| Recall@2 | 55,2 | 81,0 | **89,7** |
| All Recall@2 | 25,0 | 64,3 | **79,3** |
| nDCG@2 | 59,9 | 84,2 | **91,5** |
| Recall@5 | 75,5 | 91,8 | **95,2** |
| **All Recall@5** | 55,3 | 84,3 | **90,3** |
| nDCG@5 | 71,2 | 90,6 | **94,7** |
| Recall@10 | 90,3 | 95,3 | **96,3** |
| All Recall@10 | 80,7 | 90,7 | **92,7** |
| nDCG@10 | 77,1 | 92,0 | **95,2** |
| MRR | 84,3 | 97,1 | **98,8** |
| Evidence Recall | 75,5 | 91,8 | **95,2** |
| Evidence All | 55,3 | 84,3 | **90,3** |

Evidence Recall và Evidence All trùng với Recall@5 và All Recall@5 trong lượt đo này. Hai nhóm metric vẫn có ý nghĩa riêng vì Evidence được tính trên context sau đóng gói.

### 4.2. Số câu tìm đủ bằng chứng

| Phương pháp | Đủ bằng chứng top 2 | Đủ bằng chứng top 5 | Đủ bằng chứng top 10 |
|---|---:|---:|---:|
| BM25 | 75/300 | 166/300 | 242/300 |
| Dense | 193/300 | 253/300 | 272/300 |
| Hybrid BGE | **238/300** | **271/300** | **278/300** |

Hybrid BGE tăng All Recall@5 thêm **6,0 điểm phần trăm** so với Dense và **35,0 điểm phần trăm** so với BM25. So sánh từng QID với Dense cho thấy Hybrid tìm đủ bằng chứng ở 20 câu Dense còn thiếu, đồng thời mất đủ bằng chứng ở 2 câu Dense đã tìm đủ. Mức tăng ròng là **18 câu**.

Mức tăng này là kết quả của toàn bộ cấu hình Hybrid gồm hợp nhất ứng viên và reranker. Lượt đo chưa tách riêng đóng góp của từng bước bằng ablation.

### 4.3. Phân tích theo loại câu hỏi

| Nhóm | Phương pháp | n | Recall@5 | All Recall@5 | All Recall@10 | MRR | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| Bridge | BM25 | 150 | 70,3 | 46,0 | 67,3 | 85,8 | 74,1 |
| Bridge | Dense | 150 | 84,7 | 70,7 | 81,3 | 94,8 | 85,8 |
| Bridge | **Hybrid BGE** | 150 | **90,3** | **80,7** | **85,3** | **97,7** | **90,6** |
| Comparison | BM25 | 150 | 80,7 | 64,7 | 94,0 | 82,7 | 80,0 |
| Comparison | Dense | 150 | 99,0 | 98,0 | 100,0 | 99,3 | 98,1 |
| Comparison | **Hybrid BGE** | 150 | **100,0** | **100,0** | **100,0** | **100,0** | **99,8** |

Trên Bridge, Hybrid tìm đủ bằng chứng top 5 cho 121/150 câu, Dense cho 106/150 và BM25 cho 69/150. Mức tăng ròng so với Dense là 15 câu. Trên Comparison, Hybrid đạt 150/150, Dense đạt 147/150 và BM25 đạt 97/150. Bridge còn nhiều dư địa cải thiện hơn trong mẫu hiện tại.

### 4.4. Thời gian và chi phí

| Phương pháp | Retrieval P50 (ms) | Context token trung bình | Build index (s) | Dung lượng index (MB) | Lượt gọi LLM |
|---|---:|---:|---:|---:|---:|
| BM25 | 7,1 | 595,5 | 0,18 | 3,97 | 0 |
| Dense | 0,4 | 620,0 | 0,48 | 13,97 | 0 |
| Hybrid BGE | 759,4 | 624,5 | 0,28 | 17,94 | 0 |

Các thời gian trên ghi nhận điều kiện **đã có cache vector**. Dense dùng lại vector câu hỏi nên 0,4 ms không bao gồm chi phí mã hóa câu hỏi mới. Thời gian build Dense và Hybrid cũng tận dụng embedding tài liệu đã lưu. Dung lượng chỉ mục không bao gồm trọng số mô hình và cache embedding SQLite.

Hybrid và một tác vụ truy hồi khác có khoảng chạy đồng thời trên GPU. Vì vậy, bảng latency là số liệu mô tả lượt chạy, chưa phải phép so sánh tốc độ trong điều kiện tài nguyên được kiểm soát. Lượt đo mới về latency cần thống nhất trạng thái cache, warm-up và chạy tuần tự trên cùng phần cứng.

## 5. Phân tích lỗi truy hồi

Phân loại dưới đây dựa trên vị trí tài liệu vàng trong danh sách trả về của từng câu hỏi.

| Trạng thái bằng chứng | BM25 | Dense | Hybrid BGE |
|---|---:|---:|---:|
| Đủ trong top 5 | 166 | 253 | **271** |
| Chỉ đủ khi mở rộng từ top 5 lên top 10 | 76 | 19 | **7** |
| Vẫn thiếu trong top 10 | 58 | 28 | **22** |

BM25 có 76 câu mà bằng chứng đã nằm trong top 10 nhưng chưa đủ trong top 5. Đây là dấu hiệu cần cải thiện thứ tự xếp hạng. Hybrid chỉ còn 7 câu thuộc nhóm này.

Hybrid vẫn thiếu bằng chứng top 5 ở 29 câu, toàn bộ thuộc nhóm Bridge. Trong số đó, 7 câu tìm đủ khi mở rộng lên top 10 và 22 câu vẫn thiếu. Việc thiếu trong top 10 có thể đến từ bước tạo ứng viên, giới hạn rerank pool hoặc thứ tự cuối. Danh sách top 10 đã lưu chưa đủ để xác định nguyên nhân cụ thể cho từng câu.

## 6. Kiểm thử và tái lập

Cài môi trường và chạy kiểm thử offline bằng các lệnh sau.

```powershell
uv sync --extra ml --group dev
uv run pytest tests/test_baseline_variants.py tests/test_metrics.py tests/test_cache.py -q
uv run pytest tests/test_retrievers_smoke.py -k "bm25 or dense or hybrid" -q
```

Chuẩn bị dữ liệu, chạy đúng ba phương pháp và xuất bảng theo loại câu hỏi.

```powershell
uv run python scripts/prepare_data.py --config configs/hotpot_baseline.yaml --no-download
uv run python scripts/run_eval.py --config configs/hotpot_baseline.yaml --methods bm25,dense,hybrid --retrieval-only
uv run python scripts/make_tables.py --config configs/hotpot_baseline.yaml --group-by type
```

`--no-download` yêu cầu file HotpotQA thô đã có sẵn. Bỏ cờ này nếu cần tải dữ liệu. Lần đầu nạp BGE-M3 và BGE reranker cần tải trọng số. Khi dữ liệu và trọng số đã có cache, toàn bộ quá trình truy hồi của ba baseline có thể chạy offline mà không cần khóa Gemini.

Runner hỗ trợ resume theo QID trong `results/hotpot_common/<method>.jsonl`. Để đo lại, cần lưu kết quả vào thư mục riêng hoặc sao lưu các JSONL cũ trước khi chạy. Bảng này được tính từ thư mục kết quả riêng, không lấy các bản ghi sinh đáp án của những lượt trước.

Các kết quả gốc của máy chạy nằm trong `.cache/retrieval300-b4ac588/`, gồm `summary.json`, `local.json` chứa QID/cấu hình/hash mã nguồn, và `local/hotpot_common/{bm25,dense,hybrid}.jsonl`. Các file trong `.cache` được Git bỏ qua. Bảng số liệu trong tài liệu này được giữ trong repository để nhóm tham khảo.

## 7. Kết quả End-to-End (Sinh câu trả lời) & Đối chiếu Liên tập dữ liệu

Bên cạnh lượt đo Retrieval Only trên GPU cục bộ (Mục 4), nhóm đã hoàn tất đánh giá **End-to-End** (sử dụng cùng mô hình sinh `gemini-3.1-flash-lite`, `top_k = 5`, ngân sách `2.000` token) cho cả 3 baseline trên HotpotQA, QASPER, UltraDomain và FB-ERQA (xem bảng gốc tại [`results/hotpot_common/summary.md`](../results/hotpot_common/summary.md), [`results/repro_raptor_qasper/summary.md`](../results/repro_raptor_qasper/summary.md) và [`results/repro_lightrag_ud/summary.md`](../results/repro_lightrag_ud/summary.md)).

### 7.1. HotpotQA End-to-End (`n = 300`, `gemini-3.1-flash-lite`)

| Phương pháp | EM (%) | Token F1 (%) | Bridge EM / F1 | Comp EM / F1 | Retrieval p50 (ms) | Generation p50 (ms) | Số câu `F1 < 0.5` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25` | 45,7 | 55,5 | 36,0 / 44,9 | 55,3 / 66,1 | **19,8** | 1.731,8 | 127 |
| `dense` | 57,0 | 68,7 | 46,0 / 60,1 | 68,0 / 77,2 | 400,8 | 1.549,5 | 86 |
| **`hybrid`** *(+ `bge-reranker-v2-m3`)* | **59,3** | **71,7** | **50,0 / 64,3** | **68,7 / 79,0** | 1.245,8 | **1.223,8** | **76** |

- **`hybrid` dẫn đầu toàn bộ 11 phương pháp được khảo sát** về `EM` (**59,3%**), `Token F1` (**71,7%**), `Evidence Recall` (**95,2%**) và `All-Evidence Recall` (**90,3%**), với độ phủ bằng chứng nhóm `Comparison` đạt tuyệt đối **100,0%**.
- Khi truy hồi đã đủ bằng chứng (`evidence_all = 1`), nút thắt còn lại chuyển sang bước đọc hiểu & chuẩn hoá câu trả lời ngắn của LLM (`55/76` lỗi ở `hybrid` và `51/86` lỗi ở `dense` thuộc nhóm `generation_or_hallucination`).

### 7.2. Tổng hợp các baseline trên QASPER, UltraDomain và FB-ERQA

| Tập dữ liệu | Phương pháp | EM (%) | F1 (%) | Evidence Recall (%) | Evidence All (%) | MRR (%) | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| **QASPER** (`n = 50`) | `bm25` | 4,0 | 22,0 | 33,2 | 28,0 | 24,1 | Trượt nhiều ở bài báo dùng từ đồng nghĩa |
| **QASPER** (`n = 50`) | `dense` | **4,0** | **29,9** | **51,5** | **42,0** | 41,5 | Đạt `F1` cao nhất QASPER (bám sát câu trích nguyên văn) |
| **QASPER** (`n = 50`) | `hybrid` | **4,0** | 28,8 | 50,6 | **42,0** | **46,0** | Cao hơn `dense` về MRR nhưng thua nhẹ ở Token F1 |
| **FB-ERQA** (`n = 300`) | `bm25` *(retrieval-only)* | – | – | 86,7 | 86,7 | 79,3 | Thua `sgrag` (`95,3%` EvidRec, `88,4%` F1) |
| **UltraDomain** (`n = 40`) | `dense` | – | – | – | – | – | Thắng **46,8%** vs `lightrag` **53,2%** (`Overall`, LLM-judge) |

> **Mở rộng baseline suy luận lặp trong registry ([`ircot.py`](../src/trirag/retrievers/ircot.py)):** Ngoài 3 baseline tĩnh (`bm25`, `dense`, `hybrid`), mã nguồn còn hỗ trợ `IRCoTRetriever` (*Interleaving Retrieval with Chain-of-Thought* trên nền `DenseRetriever` + RRF qua tối đa `max_rounds` vòng, được kiểm thử đơn vị tại [test_baseline_variants.py](../tests/test_baseline_variants.py)). Phương pháp này là tùy chọn mở rộng trong codebase, chưa nằm trong bộ 11 cấu hình chấm điểm chuẩn của `hotpot_common`.

## 8. Vai trò trong so sánh với các mô hình RAG

BM25 tạo mốc truy hồi từ khóa với chi phí thấp (`45,7% EM / 55,5% F1` trên HotpotQA). Dense tạo mốc ngữ nghĩa mạnh trên cùng đơn vị tài liệu (`57,0% EM / 68,7% F1`). Hybrid BGE đạt hiệu năng End-to-End cao nhất toàn hệ thống trên tập câu hỏi Wikipedia ngắn rời rạc (`59,3% EM / 71,7% F1`, `All Recall@5 = 90,3%`), trở thành thước đo chuẩn để đánh giá giá trị gia tăng của RAPTOR (trội ở tài liệu dài phân tầng như QASPER), LightRAG (trội ở tổng hợp khái quát như UltraDomain) và SG-RAG (trội ở khớp đồ thị đa ràng buộc như FB-ERQA).

Khi so sánh chéo giữa các nhóm kiến trúc, hệ thống luôn giữ nguyên QID, kho nguồn, mô hình embedding `BAAI/bge-m3`, ngân sách `2.000` token và `Generator` dùng chung; với các phương pháp trả về nút tóm tắt hoặc cạnh đồ thị, [BENCHMARKS.md](BENCHMARKS.md) tổng hợp cả chỉ số retrieval lẫn kết quả sinh End-to-End của tất cả các cấu hình.

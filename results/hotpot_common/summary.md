# Kết quả thực nghiệm: `hotpot_common`

Lượt chạy ngày 15/12/2026, commit `b4ac588`, cấu hình `configs/hotpot_baseline.yaml`. Retrieval Only trên 300 câu HotpotQA (150 bridge + 150 comparison), kho 2.956 tài liệu, seed 42. Các metric chất lượng dùng đơn vị %.

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 300 | – | – | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 7.1 | – |
| dense | 300 | – | – | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 620.0 | 0.4 | – |
| hybrid | 300 | – | – | 95.2 | 90.3 | 95.2 | 90.3 | 98.8 | 95.2 | 624.5 | 759.4 | – |

EM, F1 và thời gian sinh để `–` vì lượt chạy này không sinh đáp án cuối.

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| bm25 | 0.2 | 0 | 0 | 0 | 4.0 |
| dense | 0.5 | 0 | 0 | 0 | 14.0 |
| hybrid | 0.3 | 0 | 0 | 0 | 17.9 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| bm25 | bridge | 150 | – | – | 70.3 | 46.0 |
| bm25 | comparison | 150 | – | – | 80.7 | 64.7 |
| dense | bridge | 150 | – | – | 84.7 | 70.7 |
| dense | comparison | 150 | – | – | 99.0 | 98.0 |
| hybrid | bridge | 150 | – | – | 90.3 | 80.7 |
| hybrid | comparison | 150 | – | – | 100.0 | 100.0 |

Thời gian lập chỉ mục và truy hồi được đo khi đã có cache embedding. Dense dùng vector truy vấn đã lưu. Hybrid có khoảng chạy đồng thời với tác vụ khác trên GPU NVIDIA RTX A4000 Laptop, nên số liệu thời gian chưa phải phép đo tốc độ trong điều kiện được kiểm soát. Dung lượng chỉ mục không bao gồm trọng số mô hình và cache SQLite.

Nguồn số liệu trên máy chạy nằm tại `.cache/retrieval300-b4ac588/local/hotpot_common/` và `.cache/retrieval300-b4ac588/summary.json`. Chi tiết phương pháp và phân tích tại [docs/BASELINES.md](../../docs/BASELINES.md).

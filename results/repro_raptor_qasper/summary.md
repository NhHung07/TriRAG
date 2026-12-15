# Kết quả thực nghiệm: `repro_raptor_qasper`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 50 | 4.0 | 22.0 | 33.2 | 28.0 | 33.2 | 28.0 | 24.1 | 27.7 | 809.1 | 0.5 | 2,718.1 |
| dense | 50 | 4.0 | 29.9 | 51.5 | 42.0 | 51.5 | 42.0 | 41.5 | 45.5 | 859.9 | 0.8 | 2,310.7 |
| hybrid | 50 | 4.0 | 28.8 | 50.6 | 42.0 | 50.6 | 42.0 | 46.0 | 45.5 | 865.2 | 43,475.4 | 2,330.8 |
| raptor | 50 | 4.0 | 28.0 | 58.7 | 48.0 | 49.2 | 44.0 | 44.8 | 44.8 | 811.8 | 1.9 | 1,365.8 |
| raptor_hybrid | 50 | 2.0 | 27.0 | 51.3 | 44.0 | 43.8 | 36.0 | 39.2 | 38.7 | 825.1 | 2.1 | 1,521.9 |
| raptor_traversal | 50 | 2.0 | 27.0 | 59.8 | 50.0 | 46.5 | 42.0 | 46.9 | 43.7 | 803.9 | 1.1 | 1,937.7 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| bm25 | 1.0 | 0 | 0 | 0 | 1.3 |
| dense | 79.8 | 0 | 0 | 0 | 4.6 |
| hybrid | 2.3 | 0 | 0 | 0 | 5.9 |
| raptor | 1,023.6 | 224 | 127177 | 29538 | 12.6 |
| raptor_hybrid | 0.4 | 0 | 0 | 0 | 0.0 |
| raptor_traversal | 0.4 | 0 | 0 | 0 | 0.0 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| bm25 | None | 50 | 4.0 | 22.0 | 33.2 | 28.0 |
| dense | None | 50 | 4.0 | 29.9 | 51.5 | 42.0 |
| hybrid | None | 50 | 4.0 | 28.8 | 50.6 | 42.0 |
| raptor | None | 50 | 4.0 | 28.0 | 58.7 | 48.0 |
| raptor_hybrid | None | 50 | 2.0 | 27.0 | 51.3 | 44.0 |
| raptor_traversal | None | 50 | 2.0 | 27.0 | 59.8 | 50.0 |

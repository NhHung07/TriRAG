# Kết quả thực nghiệm: `hotpot_common`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 300 | 40.7 | 50.1 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 3,078.4 |
| dense | 300 | 55.7 | 66.5 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 2,461.2 |
| hybrid | 300 | 56.0 | 67.5 | 95.2 | 90.3 | 95.2 | 90.3 | 98.8 | 95.2 | 624.5 | 1,245.8 | 3,010.6 |
| raptor | 300 | 53.7 | 64.2 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | 1.3 | 3,266.9 |
| raptor_hybrid | 300 | 51.3 | 61.8 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 3,121.4 |
| raptor_traversal | 300 | 15.0 | 16.8 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 3,142.7 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| bm25 | 0.5 | 0 | 0 | 0 | 4.0 |
| dense | 4,159.9 | 0 | 0 | 0 | 14.0 |
| hybrid | 0.5 | 0 | 0 | 0 | 17.9 |
| raptor | 2,361.3 | 490 | 477500 | 72171 | 35.6 |
| raptor_hybrid | 0.4 | 0 | 0 | 0 | 0.0 |
| raptor_traversal | 14.9 | 0 | 0 | 0 | 0.0 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| bm25 | bridge | 150 | 32.7 | 42.7 | 70.3 | 46.0 |
| bm25 | comparison | 150 | 48.7 | 57.6 | 80.7 | 64.7 |
| dense | bridge | 150 | 49.3 | 62.0 | 84.7 | 70.7 |
| dense | comparison | 150 | 62.0 | 70.9 | 99.0 | 98.0 |
| hybrid | bridge | 150 | 49.3 | 62.6 | 90.3 | 80.7 |
| hybrid | comparison | 150 | 62.7 | 72.4 | 100.0 | 100.0 |
| raptor | bridge | 150 | 45.3 | 58.1 | 87.7 | 76.0 |
| raptor | comparison | 150 | 62.0 | 70.2 | 98.3 | 96.7 |
| raptor_hybrid | bridge | 150 | 43.3 | 54.8 | 85.7 | 71.3 |
| raptor_hybrid | comparison | 150 | 59.3 | 68.8 | 97.7 | 95.3 |
| raptor_traversal | bridge | 150 | 10.7 | 13.0 | 33.3 | 22.0 |
| raptor_traversal | comparison | 150 | 19.3 | 20.6 | 41.0 | 25.3 |

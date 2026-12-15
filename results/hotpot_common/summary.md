# Kết quả thực nghiệm: `hotpot_common`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 300 | 45.7 | 55.5 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 1,731.8 |
| dense | 300 | 57.0 | 68.7 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 1,549.5 |
| hybrid | 300 | 59.3 | 71.7 | 95.2 | 90.3 | 95.2 | 90.3 | 98.8 | 95.2 | 624.5 | 1,245.8 | 1,223.8 |
| raptor | 300 | 57.0 | 68.8 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | 1.3 | 1,757.0 |
| raptor_hybrid | 300 | 54.0 | 65.9 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 1,288.9 |
| raptor_traversal | 300 | 15.7 | 18.4 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 1,739.1 |
| sgrag | 300 | 56.7 | 69.3 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 | 5,275.9 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| bm25 | 0.5 | 0 | 0 | 0 | 4.0 |
| dense | 4,159.9 | 0 | 0 | 0 | 14.0 |
| hybrid | 0.5 | 0 | 0 | 0 | 17.9 |
| raptor | 2,361.3 | 490 | 477500 | 72171 | 35.6 |
| raptor_hybrid | 0.4 | 0 | 0 | 0 | 0.0 |
| raptor_traversal | 14.9 | 0 | 0 | 0 | 0.0 |
| sgrag | 3,432.2 | 0 | 0 | 0 | 127.1 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| bm25 | bridge | 150 | 36.0 | 44.9 | 70.3 | 46.0 |
| bm25 | comparison | 150 | 55.3 | 66.1 | 80.7 | 64.7 |
| dense | bridge | 150 | 46.0 | 60.1 | 84.7 | 70.7 |
| dense | comparison | 150 | 68.0 | 77.2 | 99.0 | 98.0 |
| hybrid | bridge | 150 | 50.0 | 64.3 | 90.3 | 80.7 |
| hybrid | comparison | 150 | 68.7 | 79.0 | 100.0 | 100.0 |
| raptor | bridge | 150 | 47.3 | 60.7 | 87.7 | 76.0 |
| raptor | comparison | 150 | 66.7 | 76.9 | 98.3 | 96.7 |
| raptor_hybrid | bridge | 150 | 44.0 | 56.9 | 85.7 | 71.3 |
| raptor_hybrid | comparison | 150 | 64.0 | 75.0 | 97.7 | 95.3 |
| raptor_traversal | bridge | 150 | 10.7 | 13.5 | 33.3 | 22.0 |
| raptor_traversal | comparison | 150 | 20.7 | 23.4 | 41.0 | 25.3 |
| sgrag | bridge | 150 | 48.0 | 63.7 | 88.0 | 77.3 |
| sgrag | comparison | 150 | 65.3 | 74.9 | 97.7 | 97.3 |

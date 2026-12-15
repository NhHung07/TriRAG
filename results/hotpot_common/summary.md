# Kết quả thực nghiệm: `hotpot_common`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgrag | 300 | 56.7 | 69.3 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 | 5,275.9 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| sgrag | 3,432.2 | 0 | 0 | 0 | 127.1 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| sgrag | bridge | 150 | 48.0 | 63.7 | 88.0 | 77.3 |
| sgrag | comparison | 150 | 65.3 | 74.9 | 97.7 | 97.3 |

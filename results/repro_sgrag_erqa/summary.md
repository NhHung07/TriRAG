# Kết quả thực nghiệm: `repro_sgrag_erqa`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sgrag | 300 | 87.7 | 88.4 | 95.3 | 95.3 | 95.0 | 95.0 | 88.9 | 91.2 | 1,996.7 | 80.4 | 6,242.2 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| sgrag | 680.4 | 0 | 0 | 0 | 10.8 |

## 3. Phân tích theo `type`

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| sgrag | None | 300 | 87.7 | 88.4 | 95.3 | 95.3 |

# HotpotQA · Retrieval Only

Ba baseline cùng truy hồi trên **2.956 tài liệu** cho **300 câu hỏi** HotpotQA Dev Distractor, gồm 150 câu bridge và 150 câu comparison. Lượt đo ngày 15/12/2026 dùng [hotpot_baseline.yaml](../../configs/hotpot_baseline.yaml), seed 42 và commit `b4ac588`.

| method | n | em | f1 | evidence_recall | evidence_all | recall@5 | all_recall@5 | mrr | ndcg@10 | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 300 | 45.7 | 55.5 | 75.5 | 55.3 | 75.5 | 55.3 | 84.3 | 77.1 | 595.5 | 19.8 | 1,731.8 |
| dense | 300 | 57.0 | 68.7 | 91.8 | 84.3 | 91.8 | 84.3 | 97.1 | 92.0 | 619.9 | 400.8 | 1,549.5 |
| hybrid | 300 | 59.3 | 71.7 | 95.2 | 90.3 | 95.2 | 90.3 | 98.8 | 95.2 | 624.5 | 1,245.8 | 1,223.8 |
| lightrag | 300 | – | – | 91.3 | 84.0 | 87.5 | 77.0 | 94.7 | 86.9 | 1,978.9 | 3,009.9 | – |
| lightrag_global | 300 | – | – | 49.0 | 35.0 | 46.7 | 30.7 | 59.9 | 48.6 | 1,982.2 | 236.7 | – |
| lightrag_local | 300 | – | – | 87.7 | 78.0 | 85.2 | 73.3 | 94.3 | 85.8 | 1,972.3 | 225.1 | – |
| lightrag_naive | 300 | – | – | 91.3 | 84.0 | 88.3 | 78.7 | 95.0 | 88.7 | 1,374.4 | 7.3 | – |
| raptor | 300 | 57.0 | 68.8 | 93.0 | 86.3 | 86.2 | 73.7 | 96.8 | 89.0 | 659.4 | 1.3 | 1,757.0 |
| raptor_hybrid | 300 | 54.0 | 65.9 | 91.7 | 83.3 | 86.5 | 74.3 | 94.4 | 86.9 | 648.2 | 22.9 | 1,288.9 |
| raptor_traversal | 300 | 15.7 | 18.4 | 37.2 | 23.7 | 30.7 | 16.7 | 43.0 | 33.2 | 749.4 | 2.2 | 1,739.1 |
| sgrag | 300 | 56.7 | 69.3 | 92.8 | 87.3 | 76.0 | 60.0 | 61.4 | 66.8 | 1,823.4 | 850.2 | 5,275.9 |

**All Recall@5** đo tỷ lệ câu hỏi có đủ mọi tài liệu bằng chứng trong 5 kết quả đầu. Các điểm chất lượng trong báo cáo dùng đơn vị %.

| Baseline | Đủ bằng chứng trong top 5 | All Recall@5 | Recall@5 | MRR@10 | nDCG@10 | Evidence Recall | Evidence All |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 166/300 | 55.3 | 75.5 | 84.3 | 77.1 | 75.5 | 55.3 |
| Dense | 253/300 | 84.3 | 91.8 | 97.1 | 92.0 | 91.8 | 84.3 |
| Hybrid BGE | 271/300 | 90.3 | 95.2 | 98.8 | 95.2 | 95.2 | 90.3 |
| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| bm25 | 0.5 | 0 | 0 | 0 | 4.0 |
| dense | 4,159.9 | 0 | 0 | 0 | 14.0 |
| hybrid | 0.5 | 0 | 0 | 0 | 17.9 |
| lightrag | 617.2 | 150 | 280729 | 84407 | 408.6 |
| lightrag_global | 3.9 | 0 | 0 | 0 | 0.0 |
| lightrag_local | 3.4 | 0 | 0 | 0 | 0.0 |
| lightrag_naive | 3.7 | 0 | 0 | 0 | 0.0 |
| raptor | 2,361.3 | 490 | 477500 | 72171 | 35.6 |
| raptor_hybrid | 0.4 | 0 | 0 | 0 | 0.0 |
| raptor_traversal | 14.9 | 0 | 0 | 0 | 0.0 |
| sgrag | 3,432.2 | 0 | 0 | 0 | 127.1 |

Evidence Recall và Evidence All được tính theo ID tài liệu trong ngữ cảnh sau khi đóng gói tối đa 5 tài liệu với ngân sách 2.000 token. Trong lượt đo này, hai điểm đó trùng với Recall@5 và All Recall@5.

| method | type | n | em | f1 | evidence_recall | evidence_all |
|---|---|---|---|---|---|---|
| bm25 | bridge | 150 | 36.0 | 44.9 | 70.3 | 46.0 |
| bm25 | comparison | 150 | 55.3 | 66.1 | 80.7 | 64.7 |
| dense | bridge | 150 | 46.0 | 60.1 | 84.7 | 70.7 |
| dense | comparison | 150 | 68.0 | 77.2 | 99.0 | 98.0 |
| hybrid | bridge | 150 | 50.0 | 64.3 | 90.3 | 80.7 |
| hybrid | comparison | 150 | 68.7 | 79.0 | 100.0 | 100.0 |
| lightrag | bridge | 150 | – | – | 86.3 | 75.3 |
| lightrag | comparison | 150 | – | – | 96.3 | 92.7 |
| lightrag_global | bridge | 150 | – | – | 65.0 | 52.0 |
| lightrag_global | comparison | 150 | – | – | 33.0 | 18.0 |
| lightrag_local | bridge | 150 | – | – | 79.0 | 63.3 |
| lightrag_local | comparison | 150 | – | – | 96.3 | 92.7 |
| lightrag_naive | bridge | 150 | – | – | 84.3 | 71.3 |
| lightrag_naive | comparison | 150 | – | – | 98.3 | 96.7 |
| raptor | bridge | 150 | 47.3 | 60.7 | 87.7 | 76.0 |
| raptor | comparison | 150 | 66.7 | 76.9 | 98.3 | 96.7 |
| raptor_hybrid | bridge | 150 | 44.0 | 56.9 | 85.7 | 71.3 |
| raptor_hybrid | comparison | 150 | 64.0 | 75.0 | 97.7 | 95.3 |
| raptor_traversal | bridge | 150 | 10.7 | 13.5 | 33.3 | 22.0 |
| raptor_traversal | comparison | 150 | 20.7 | 23.4 | 41.0 | 25.3 |
| sgrag | bridge | 150 | 48.0 | 63.7 | 88.0 | 77.3 |
| sgrag | comparison | 150 | 65.3 | 74.9 | 97.7 | 97.3 |

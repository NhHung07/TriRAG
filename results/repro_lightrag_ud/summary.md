# Kết quả thực nghiệm: `repro_lightrag_ud`

## 1. Chất lượng truy hồi & sinh câu trả lời

| method | n | context_tokens | retrieval_ms_p50 | generation_ms_p50 |
|---|---|---|---|---|
| dense | 40 | 2,000.0 | 17.9 | 5,485.1 |
| lightrag | 40 | 1,992.2 | 1,118.0 | 1,845.1 |
| lightrag_naive | 40 | 1,983.3 | 12.8 | 3,451.7 |

## 2. Chi phí lập chỉ mục

| method | index_s | index_llm_calls | index_llm_in_tok | index_llm_out_tok | index_mb |
|---|---|---|---|---|---|
| dense | 13.6 | 0 | 0 | 0 | 1.1 |
| lightrag | 679.7 | 278 | 642808 | 103564 | 24.7 |
| lightrag_naive | 0.1 | 0 | 0 | 0 | 0.0 |

## 3. Chấm cặp LLM-as-a-Judge (Win-rate)

*(Model sinh: `gemini-3.1-flash-lite`; model chấm: `gemini-3-flash-preview`, đảo thứ tự A/B 2 lượt/câu trên 40 câu hỏi; các phiếu `Tie` không tính vào tử/mẫu thắng-thua)*

| Cặp so sánh (A vs B) | Tiêu chí | A win (%) | B win (%) | Số phiếu hợp lệ (`n_votes`) |
|---|---|---:|---:|---:|
| `lightrag` vs `dense` | Comprehensiveness | 53.2 | 46.8 | 79 |
| `lightrag` vs `dense` | Diversity | 55.1 | 44.9 | 78 |
| `lightrag` vs `dense` | Empowerment | 49.4 | 50.6 | 79 |
| `lightrag` vs `dense` | **Overall** | **53.2** | **46.8** | **79** |
| `lightrag` vs `lightrag_naive` | Comprehensiveness | 50.0 | 50.0 | 56 |
| `lightrag` vs `lightrag_naive` | Diversity | 46.2 | 53.8 | 52 |
| `lightrag` vs `lightrag_naive` | Empowerment | 48.3 | 51.7 | 58 |
| `lightrag` vs `lightrag_naive` | **Overall** | **53.4** | **46.6** | **58** |

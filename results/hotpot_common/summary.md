# HotpotQA · Retrieval Only

Ba baseline cùng truy hồi trên **2.956 tài liệu** cho **300 câu hỏi** HotpotQA Dev Distractor, gồm 150 câu bridge và 150 câu comparison. Lượt đo ngày 15/12/2026 dùng [hotpot_baseline.yaml](../../configs/hotpot_baseline.yaml), seed 42 và commit `b4ac588`.

## 1. Kết quả tổng thể

**All Recall@5** đo tỷ lệ câu hỏi có đủ mọi tài liệu bằng chứng trong 5 kết quả đầu. Các điểm chất lượng trong báo cáo dùng đơn vị %.

| Baseline | Đủ bằng chứng trong top 5 | All Recall@5 | Recall@5 | MRR@10 | nDCG@10 | Evidence Recall | Evidence All |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 166/300 | 55.3 | 75.5 | 84.3 | 77.1 | 75.5 | 55.3 |
| Dense | 253/300 | 84.3 | 91.8 | 97.1 | 92.0 | 91.8 | 84.3 |
| Hybrid BGE | 271/300 | 90.3 | 95.2 | 98.8 | 95.2 | 95.2 | 90.3 |

Evidence Recall và Evidence All được tính theo ID tài liệu trong ngữ cảnh sau khi đóng gói tối đa 5 tài liệu với ngân sách 2.000 token. Trong lượt đo này, hai điểm đó trùng với Recall@5 và All Recall@5.

## 2. Xếp hạng theo độ sâu truy hồi

| Baseline | k | Recall@k | All Recall@k | nDCG@k |
|---|---:|---:|---:|---:|
| BM25 | 2 | 55.2 | 25.0 | 59.9 |
| Dense | 2 | 81.0 | 64.3 | 84.2 |
| Hybrid BGE | 2 | 89.7 | 79.3 | 91.5 |
| BM25 | 5 | 75.5 | 55.3 | 71.2 |
| Dense | 5 | 91.8 | 84.3 | 90.6 |
| Hybrid BGE | 5 | 95.2 | 90.3 | 94.7 |
| BM25 | 10 | 90.3 | 80.7 | 77.1 |
| Dense | 10 | 95.3 | 90.7 | 92.0 |
| Hybrid BGE | 10 | 96.3 | 92.7 | 95.2 |

## 3. Kết quả theo loại câu hỏi

| Baseline | Loại câu hỏi | Đủ bằng chứng trong top 5 | Recall@5 | All Recall@5 | All Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | bridge | 69/150 | 70.3 | 46.0 | 67.3 | 85.8 | 74.1 |
| Dense | bridge | 106/150 | 84.7 | 70.7 | 81.3 | 94.8 | 85.8 |
| Hybrid BGE | bridge | 121/150 | 90.3 | 80.7 | 85.3 | 97.7 | 90.6 |
| BM25 | comparison | 97/150 | 80.7 | 64.7 | 94.0 | 82.7 | 80.0 |
| Dense | comparison | 147/150 | 99.0 | 98.0 | 100.0 | 99.3 | 98.1 |
| Hybrid BGE | comparison | 150/150 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 |

## 4. Độ trễ truy hồi

| Baseline | P50 (ms/câu) |
|---|---:|
| BM25 | 7.1 |
| Dense | 0.4 |
| Hybrid BGE | 759.4 |

Dense dùng lại vector truy vấn đã lưu. Hybrid BGE có thời gian chạy đồng thời với tác vụ khác trên GPU. Độ trễ trên phản ánh điều kiện của lượt đo này.

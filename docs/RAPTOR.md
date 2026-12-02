# RAPTOR — Truy hồi phân cấp dựa trên cây tóm tắt đệ quy

> **Phụ trách (nhánh `trinhquang`)**: Trịnh Thiên Quang — Thành phần **Hướng 1: RAPTOR** (*Recursive Abstractive Processing for Tree-Organized Retrieval*, Sarthi et al., ICLR 2024) trong hệ thống `TriRAG`.

---

## 1. Tổng quan phương pháp & Luồng xử lý trong `TriRAG`

RAPTOR tổ chức kho tài liệu thành **cây phân cấp đa tầng** để khắc phục hạn chế của RAG truyền thống khi câu hỏi đòi hỏi cả chi tiết cục bộ lẫn tổng hợp ý xuyên nhiều đoạn:

1. **Tầng lá (Layer 0)**: Cắt từng `Document` thành các chunk dài tối đa `leaf_tokens` (mặc định `200` tokens) bằng `split_document()`, giữ nguyên `source_doc_id` về tài liệu gốc.
2. **Mã hoá (Embedding)**: Dùng chung `Embedder` của dự án (SQLite vector cache) để so sánh công bằng với `BM25`, `Dense`, `Hybrid`, `LightRAG`, `SG-RAG`.
3. **Phân cụm & Tóm tắt đệ quy (UMAP + GMM)**:
   - Áp dụng giảm chiều phi tuyến UMAP và Gaussian Mixture Model (soft clustering theo ngưỡng `threshold`) từ mã nguồn tác giả [`third_party/raptor`](../third_party/raptor).
   - Mỗi cụm được tóm tắt ngắn gọn qua `CachedLLM` (`index_llm`) thành 1 nút cha ở tầng `L + 1`, lặp tới tối đa `num_layers` tầng.
4. **Các chế độ truy hồi trên cây**:
   - **`collapsed` (`collapsed_tree`, mặc định)**: Trải phẳng toàn bộ nút lá và nút tóm tắt ở mọi tầng vào cùng một không gian vector, xếp hạng theo cosine similarity và lấy `top_k`.
   - **`traversal` (`tree_traversal`)**: Duyệt từ tầng cao nhất xuống tầng lá, mỗi tầng giữ `branch_k` nút gần câu hỏi nhất rồi mở rộng các nút con.
   - **`hybrid_collapsed` (`raptor_hybrid` — cải tiến đề xuất, 0 lượt LLM thêm)**: Kết hợp Dense cosine + BM25 lexical score trên toàn bộ các nút của cây RAPTOR bằng Reciprocal Rank Fusion (RRF), kèm cơ chế neo tối thiểu `min_leaf_items` nút lá gốc trong `top_k` để giữ nguyên vẹn con số/thuật ngữ/tên riêng dễ bị làm mờ qua bước tóm tắt.
   - Cả 3 chế độ dùng chung đúng 1 cây thông qua `share_index_from: raptor` (tiết kiệm 100% chi phí gọi LLM tóm tắt cho các biến thể ablation).
5. **Truy vết nguồn (`source_doc_ids`)**: Với nút tóm tắt (tầng $\ge 1$), hợp đệ quy tất cả `source_doc_id` của các nút lá con cháu và sắp xếp theo độ tương đồng lá cao nhất với truy vấn để tính chính xác `Evidence Recall`, `MRR`, `nDCG@k`.

---

## 2. Minh bạch mã nguồn kế thừa vs. phần tự viết / chỉnh sửa

| Thành phần | Nguồn kế thừa | Phần tự viết hoặc chỉnh sửa |
|---|---|---|
| Lõi dựng cây RAPTOR | [`third_party/raptor`](../third_party/raptor) (`parthsarthi03/raptor`, commit ghim `7da1d48`) | — |
| Adapter tích hợp `TriRAG` | — | [`src/trirag/retrievers/raptor_adapter.py`](../src/trirag/retrievers/raptor_adapter.py):<br>• `_import_raptor()`: nạp trực tiếp submodule cần dùng, bỏ qua `raptor/__init__.py` để không kéo theo `QAModels`/`T5` nặng và không treo mạng khi thiếu cache `tiktoken`.<br>• `_SafeClustering`: sửa lỗi đệ quy vô tận khi cụm vượt `max_length_in_cluster` hoặc kích thước cụm nhỏ hơn ngưỡng UMAP; tự động co `reduction_dimension` cho từng bài báo ngắn.<br>• Hỗ trợ `share_index_from` để chia sẻ cây giữa `collapsed` và `traversal`, chuẩn hoá tên chế độ (`collapsed_tree`/`tree_traversal`), thống kê chi tiết `tree_stats()`, và xếp hạng `source_doc_ids` theo điểm lá. |
| Loader bộ dữ liệu QASPER | — | [`src/trirag/data/qasper.py`](../src/trirag/data/qasper.py): bổ sung trích xuất chú thích `figures_and_tables` (khớp nhãn `FLOAT SELECTED:`), ánh xạ bằng chứng cấp `section_name`, và chuẩn hoá khoảng trắng để không bỏ sót tài liệu vàng. |
| Cấu hình, Notebook & Kiểm thử | — | [`configs/repro_raptor_qasper.yaml`](../configs/repro_raptor_qasper.yaml) (so sánh `bm25`, `dense`, `hybrid`, `raptor`, `raptor_traversal`, `raptor_hybrid`), [`notebooks/RAPTOR_Colab_T4.ipynb`](../notebooks/RAPTOR_Colab_T4.ipynb) (notebook chạy trên Colab GPU T4 + Google Drive), và [`tests/test_raptor.py`](../tests/test_raptor.py) (unit/smoke tests chạy 100% offline). |

---

## 3. Kiểm thử nhanh (Offline, 0 tốn API quota)

```bash
# Kiểm tra toàn bộ unit & smoke test của RAPTOR + QASPER (dùng HashEmbedder + FakeBackend)
pytest tests/test_raptor.py tests/test_cache.py tests/test_metrics.py -v
```

---

## 4. Kế hoạch chạy thực nghiệm RAPTOR (QASPER & HotpotQA)

1. **Tái lập trên QASPER** ([`configs/repro_raptor_qasper.yaml`](../configs/repro_raptor_qasper.yaml)):
   ```bash
   # Bước 1: Tải và tiền xử lý tập con QASPER (15 bài báo, tối đa 100 câu hỏi)
   python scripts/prepare_data.py --config configs/repro_raptor_qasper.yaml

   # Bước 2: Chạy thử nghiệm phần truy hồi trước (kiểm tra chỉ mục & độ đo không tốn quota sinh câu trả lời)
   python scripts/run_eval.py --config configs/repro_raptor_qasper.yaml --methods bm25,dense,hybrid,raptor,raptor_traversal --retrieval-only

   # Bước 3: Chạy đầy đủ (cần GEMINI_API_KEY trong .env), xuất bảng và lấy mẫu lỗi
   python scripts/run_eval.py --config configs/repro_raptor_qasper.yaml
   python scripts/make_tables.py --config configs/repro_raptor_qasper.yaml
   python scripts/error_sample.py --config configs/repro_raptor_qasper.yaml
   ```
2. **So sánh chung trên HotpotQA** ([`configs/hotpot_common.yaml`](../configs/hotpot_common.yaml)):
   Chạy `raptor` trên cùng kho tài liệu và ngân sách `2000` tokens với `bm25`, `dense`, `hybrid`, `lightrag`, `sgrag`, đối chiếu `EM`, `F1`, `Evidence Recall`, thời gian lập chỉ mục, số lượt gọi LLM và phân tích lỗi.

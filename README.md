# RAG-small: Benchmark truy xuất tài liệu FastAPI

Dự án thử nghiệm một pipeline Retrieval-Augmented Generation (RAG) trên tài liệu FastAPI. Benchmark so sánh truy xuất dense, hybrid (dense + BM25) và hybrid có reranker; sau khi truy xuất, Ollama sinh câu trả lời dựa trên các đoạn được lấy ra.

## Pipeline

```text
Câu hỏi
   ├── Naive: Dense retrieval ───────────────────────────┐
   └── Hybrid: Dense + BM25 → Reciprocal Rank Fusion ────┤
                          → (tuỳ chọn) CrossEncoder ─────┤
                                                         ↓
                                             Top 5 đoạn → Ollama
```

### Các thành phần hiện tại

| Thành phần | Cấu hình / cách hoạt động |
|---|---|
| Chunking | Đọc các tài liệu trong manifest; kích thước 800 ký tự, overlap 120 ký tự. |
| Dense retriever | Embedding `nomic-embed-text` qua Ollama; xếp hạng bằng tích vô hướng của vector đã chuẩn hoá. |
| Sparse retriever | BM25 (`rank_bm25`), token hoá theo chữ/số ASCII và dấu gạch dưới. |
| Fusion | Reciprocal Rank Fusion (RRF), `rrf_k=60`; lấy tối đa 30 kết quả từ mỗi retriever, hợp nhất tối đa 20 ứng viên. |
| Giới hạn theo tài liệu | Tối đa 2 chunk/doc trong danh sách ứng viên RRF; kết quả cuối tối đa 1 chunk/doc. |
| Reranker | `BAAI/bge-reranker-base`, chấm cặp câu hỏi và chuỗi `title + nội dung chunk`. Bản hiện tại kết hợp thứ hạng RRF 75% và thứ hạng CrossEncoder 25% bằng Reciprocal Rank Fusion. |
| Generator | Model Ollama `qwen2.5-coder:7b`, sinh câu trả lời dựa trên tối đa 5 chunk được truy xuất. |

## Các cấu hình benchmark

| Chế độ | Thành phần truy xuất | Xếp hạng cuối |
|---|---|---|
| `naive` | Dense retrieval (`nomic-embed-text`) | Top 5 dense |
| `hybrid` | Dense + BM25 | RRF, top 5, tối đa 1 chunk/doc |
| `hybrid_rerank` | Dense + BM25 → RRF lấy 20 ứng viên | Kết hợp thứ hạng RRF và CrossEncoder, top 5, tối đa 1 chunk/doc |

`hybrid_rerank` không chỉ dùng điểm CrossEncoder thuần: bản hiện tại giữ tín hiệu thứ hạng ban đầu để giảm việc tài liệu tốt bị đẩy xuống sâu khi reranker đánh giá khác với benchmark.

## Kết quả benchmark

Các số dưới đây là hai lần chạy được cung cấp trong quá trình phát triển. Run 1 là trước bước kết hợp thứ hạng RRF/CrossEncoder; Run 2 là sau thay đổi đó.

| Chế độ | Recall@5 (Run 1) | MRR (Run 1) | Latency (Run 1) | Recall@5 (Run 2) | MRR (Run 2) | Latency (Run 2) |
|---|---:|---:|---:|---:|---:|---:|
| `naive` | 1.0000 | 0.8889 | 22.37 s | 0.9545 | 0.8333 | 23.02 s |
| `hybrid` | 1.0000 | 0.8889 | 21.91 s | 1.0000 | 0.8750 | 20.96 s |
| `hybrid_rerank` | 0.8889 | 0.6667 | 22.38 s | 1.0000 | 0.8409 | 22.24 s |

| Chế độ | Abstention rate (Run 1) | Abstention rate (Run 2) |
|---|---:|---:|
| `naive` | 1.0000 | 1.0000 |
| `hybrid` | 1.0000 | 1.0000 |
| `hybrid_rerank` | 1.0000 | 1.0000 |

### Cách đọc kết quả

- **Recall@5**: tỷ lệ câu hỏi có đáp án mà tài liệu `expected_doc_id` xuất hiện trong top 5. Các câu không có tài liệu đáp án (`expected_doc_id: null`) không được tính.
- **MRR (Mean Reciprocal Rank)**: trung bình nghịch đảo thứ hạng của tài liệu đáp án; tài liệu ở hạng 1 đóng góp `1`, hạng 2 đóng góp `1/2`, v.v. Chỉ cần tài liệu đúng xuất hiện nhưng ở hạng thấp thì recall vẫn có thể giữ nguyên trong khi MRR giảm.
- **Abstention rate**: tỷ lệ câu được đánh dấu không thể trả lời mà câu trả lời có chứa `NOT_FOUND`. Đây không phải độ chính xác của câu trả lời trên các câu hỏi có đáp án.
- **Latency**: thời gian trung bình mỗi câu, gồm truy xuất và sinh câu trả lời; kết quả phụ thuộc máy, cache và thời gian phản hồi của Ollama.

Run 2 cho thấy hybrid đạt MRR cao nhất (`0.8750`). Thay đổi reranker cải thiện `hybrid_rerank` từ `0.6667` lên `0.8409` MRR và từ `0.8889` lên `1.0000` Recall@5 trong các lần chạy được báo cáo, nhưng vẫn chưa vượt hybrid về MRR.

**Lưu ý so sánh:** đây là các lần chạy benchmark, chưa phải ablation có kiểm soát tuyệt đối. Điểm `naive` và `hybrid` cũng thay đổi giữa hai lần chạy, vì vậy không nên quy toàn bộ khác biệt cho thay đổi reranker. Để kết luận chắc chắn, cần cố định manifest, evaluation set, cấu hình, model và cache; sau đó chạy từng biến thể trên cùng dữ liệu và so sánh theo từng câu hỏi. Các chỉ số này đánh giá truy xuất và từ chối câu hỏi không trả lời được, không đánh giá đầy đủ tính đúng đắn/ngữ nghĩa của câu trả lời sinh ra.

## Chạy benchmark

### Yêu cầu

- Python và các thư viện Python mà project sử dụng.
- Ollama đang chạy tại URL được khai báo trong `config/benchmark.yaml`.
- Các model Ollama đã tải: `nomic-embed-text` và `qwen2.5-coder:7b`.
- `BAAI/bge-reranker-base` được tải từ Hugging Face khi chạy chế độ rerank lần đầu.

Từ thư mục gốc repository:

```powershell
python -m scripts.run_benchmark
```

Chạy một hoặc một số chế độ:

```powershell
python -m scripts.run_benchmark --modes hybrid_rerank
python -m scripts.run_benchmark --modes naive hybrid
```

Các tham số như manifest, evaluation set, chunking, model, số ứng viên và `top_k` được cấu hình trong [`config/benchmark.yaml`](config/benchmark.yaml). Bộ câu hỏi đánh giá hiện nằm trong [`data/eval.json`](data/eval.json).

### Đầu ra

Benchmark ghi kết quả vào thư mục `artifacts/`:

- `report.json`: metric tổng hợp cho các chế độ đã chạy.
- `answers_<mode>.json`: câu trả lời, tài liệu được truy xuất và thông tin từng câu hỏi.
- `embeddings.npy`: cache embedding của corpus, được tạo nếu chưa tồn tại.

```

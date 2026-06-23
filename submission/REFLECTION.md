# Reflection — Lab 19

**Tên:** Đoàn Thị Thu Linh
**Mã học viên:** 2A202600964
**Cohort:** A20-K1
**Path đã chạy:** lite

---

## Câu hỏi (≤ 200 chữ)

> Trên golden set 50 queries, mode nào thắng ở loại query nào (`exact` /
> `paraphrase` / `mixed`), và tại sao? Khi nào bạn **không** dùng hybrid
> (i.e. khi nào pure BM25 hoặc pure vector là lựa chọn đúng)?

Trên 50 golden queries, kết quả Precision@10 cho thấy:

- **Exact queries** (15 queries): BM25 = Hybrid = 96.7% > Semantic 88.7%. BM25 thắng vì query chứa chính xác từ kỹ thuật trong corpus — keyword matching đủ mạnh, vector không đóng góp thêm.
- **Paraphrase queries** (15 queries): cả 3 mode đều thấp (BM25 33.3%, Hybrid 32.0%, Semantic 24.0%). Embedding model `bge-small-en` được train chủ yếu trên tiếng Anh nên semantic recall trên tiếng Việt paraphrase yếu.
- **Mixed queries** (20 queries): Hybrid 100% > Semantic 98.5% > BM25 97.0%. Hybrid thắng rõ nhờ kết hợp được cả hai tín hiệu.

**Khi không dùng hybrid:** (1) Corpus hoàn toàn structured/keyword-based (catalog sản phẩm có SKU, log search) → BM25 đủ, hybrid chỉ thêm latency. (2) Hệ thống realtime cực low-latency (<5ms) mà BM25 P99 đã đạt yêu cầu. (3) Corpus ngôn ngữ đặc thù chưa có embedding model tốt → semantic signal nhiễu, pure BM25 chính xác hơn.

---

## Điều ngạc nhiên nhất khi làm lab này

Feast online lookup với SQLite đạt P99 = 0.86ms — nhanh hơn kỳ vọng. Điều này cho thấy với quy mô nhỏ (<10K entities), SQLite local hoàn toàn đủ dùng cho production thay vì phải triển khai Redis.

---

## Bonus challenge

  - `bonus/ARCHITECTURE.md`: thiết kế AI memory system với 3 architecture decisions (chunking, feature schema, freshness), sơ đồ kiến trúc, Vietnamese-context considerations.
  - `bonus/agent.py`: `HybridMemoryAgent` với `remember()` + `recall()` kết hợp Qdrant hybrid search (BM25 + vector + RRF k=60) và Feast online lookup.
  - `bonus/demo.py`: 5 queries minh hoạ, `python bonus/demo.py` exits 0.

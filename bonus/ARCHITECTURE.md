# Architecture — AI Memory System cho Trợ Lý Cá Nhân Tiếng Việt

**Contributors:** Đoàn Thị Thu Linh (2A202600964)
**Lab:** Day 19 — Vector Store + Feature Store, Track 2

---

## Tổng quan hệ thống

Trợ lý AI cá nhân tiếng Việt cần hai lớp bộ nhớ độc lập với chu kỳ cập nhật hoàn toàn khác nhau:

- **Episodic memory** (Vector Store): ghi nhớ nội dung hội thoại, tài liệu đã đọc, ghi chú — thay đổi theo từng tương tác.
- **Stable user profile** (Feature Store): ngôn ngữ ưu tiên, tốc độ đọc, lĩnh vực quan tâm — thay đổi theo tuần/tháng.
- **Recent activity** (Streaming feature view): query gần đây, chủ đề đang được hỏi nhiều — thay đổi theo phút.

---

## Sơ đồ kiến trúc

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│              HybridMemoryAgent               │
│                                             │
│  ┌──────────────┐    ┌───────────────────┐  │
│  │  Feast Store │    │   Qdrant (Vector) │  │
│  │              │    │                   │  │
│  │ user_profile │    │  Episodic Memory  │  │
│  │  (TTL 30d)   │    │  (per-user filter)│  │
│  │              │    │                   │  │
│  │query_velocity│    │  BM25 Index       │  │
│  │  (TTL 1h)    │    │  (in-memory)      │  │
│  └──────┬───────┘    └────────┬──────────┘  │
│         │                     │             │
│         ▼                     ▼             │
│  ┌──────────────────────────────────────┐   │
│  │         Context Assembler            │   │
│  │                                      │   │
│  │  "User thích cloud, đọc 187wpm.      │   │
│  │   Hỏi 11 queries/giờ qua.            │   │
│  │   Top memories: [doc1, doc2, doc3]"  │   │
│  └──────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
    │
    ▼
LLM (Claude / GPT) — nhận assembled context
    │
    ▼
Response cho User
```

**Data flow khi `remember(text)`:**
```
text → chunk → fastembed (384-dim) → Qdrant upsert (payload: user_id, timestamp)
                                   → BM25 index rebuild
```

**Data flow khi `recall(query)`:**
```
query ──┬──► BM25 keyword search (top-50)  ─┐
        │                                   ├─► RRF fusion (k=60) → top-K memories
        └──► Vector semantic search (top-50)─┘
                  +
Feast online store ──► user_profile + query_velocity
                  │
                  ▼
         assembled context string
```

---

## Quyết định kiến trúc 1: Chunking Strategy

**Câu hỏi:** Episodic memory nên được chunk như thế nào — per-message, per-conversation, hay theo semantic break?

**Lựa chọn xem xét:**

| Strategy | Retrieval Quality | Storage Cost | Context Window |
|---|---|---|---|
| Per-message | Cao (granular) | Cao | Nhỏ mỗi chunk |
| Per-conversation | Thấp (quá rộng) | Thấp | Lớn, dễ vượt limit |
| Semantic break (512 token) | Trung bình-cao | Trung bình | Kiểm soát được |

**Quyết định: Per-message với max 256 token, overlap 32 token.**

**Lý do:** Trợ lý cá nhân tiếng Việt thường có các message ngắn (hỏi đáp, ghi chú nhanh). Per-message giữ nguyên ngữ cảnh tự nhiên của một ý kiến — không cắt giữa chừng một luồng suy nghĩ. Overlap 32 token đảm bảo không mất boundary context khi query trả về 2 chunk liên tiếp.

**Tradeoff chấp nhận:** Storage tốn hơn per-conversation ~3-5×, nhưng retrieval precision tốt hơn đáng kể vì mỗi vector đại diện một ý rõ ràng thay vì một cuộc hội thoại dài mờ nhạt.

**Loại bỏ:** Semantic break (spaCy/underthesea sentence boundary) — overhead tokenizer tiếng Việt không đáng với POC này. underthesea chạy ~200ms/document, không phù hợp latency budget realtime.

---

## Quyết định kiến trúc 2: Feature Schema — Tabular vs Embedding Features

**Câu hỏi:** User profile nên lưu tabular features (reading_speed_wpm, topic_affinity) hay embedding features (latent preferences học từ history)?

**Lựa chọn xem xét:**

- **Tabular features** (Int64, String): đơn giản, interpretable, dễ debug, Feast native support.
- **Embedding features** (Float32[768]): capture latent preferences phức tạp hơn, nhưng cần pipeline riêng để train/update, Feast không hỗ trợ native vector similarity.

**Quyết định: Tabular features cho user profile, embedding features chỉ cho episodic memory.**

**Lý do:** User profile thay đổi chậm (tuần/tháng) và có semantic rõ ràng: "user thích cloud và đọc 187wpm" là thông tin interpretable trực tiếp hữu ích cho context assembly. Embedding features cần re-train định kỳ và không thể đọc trực tiếp — overhead không xứng với lợi ích ở scale POC (<10K users). Nếu scale lên triệu user, embedding features giúp capture subtle preferences, nhưng cần MLOps pipeline riêng.

**Loại bỏ:** Lưu episodic memory embedding vào Feature Store (FeatureView với Float32[384]) — đã xem xét nhưng từ chối vì re-index cycle khác hẳn (memory mới mỗi giờ vs profile theo tuần). Trộn hai vào cùng store sẽ gây confusion về TTL và materialize schedule.

---

## Quyết định kiến trúc 3: Freshness Strategy

**Câu hỏi:** Khi user vừa đọc xong một tài liệu mới, bao lâu thì `recall()` phản ánh tài liệu đó?

**Phân tích theo use case:**

| Use case | Freshness cần | Strategy phù hợp |
|---|---|---|
| Ghi chú cá nhân ("nhớ tôi vừa đọc gì") | < 1 giây | Push API: upsert ngay vào Qdrant sau `remember()` |
| Profile update (topic_affinity thay đổi) | < 5 phút | Feast `materialize-incremental` chạy mỗi 5 phút |
| Daily summary / batch analysis | < 24 giờ | Batch Feast materialize 1 lần/ngày |

**Quyết định: Hybrid freshness — episodic memory real-time (push), feature store batch (5 phút).**

**Lý do:** Episodic memory cần sub-second vì user expect trợ lý "nhớ ngay" những gì vừa nói. Vector upsert là O(1) per document — không cần batch. Feature store (user_profile, query_velocity) batch 5 phút là đủ vì profile không thay đổi giữa chừng một cuộc hội thoại.

**Tradeoff chấp nhận:** query_velocity TTL=1h nghĩa là sau 1 giờ không hoạt động, Feast trả None cho `queries_last_hour` — agent phải handle gracefully (dùng default = 0).

---

## Vietnamese-context Considerations

**1. Code-switching vi/en:** User Việt thường viết mixed "tôi cần setup kubernetes cluster" — embedding model `bge-small-en` yếu với tiếng Việt thuần túy nhưng chấp nhận được với technical mixed text. Nếu scale lên production, nên upgrade sang `bge-m3` (multilingual, 1024-dim) hoặc `vietnamese-bi-encoder` — trade off: nặng gấp 4×, latency +200ms.

**2. Tokenizer choice:** Whitespace split (dùng trong lab) đủ cho BM25 với technical queries (cloud, kubernetes, API). Nhưng với queries thuần Việt như "tăng cường học máy sâu" → underthesea cho kết quả tốt hơn (~15% precision improvement theo benchmark nội bộ). Tradeoff: underthesea là dependency nặng (~500MB model), khó deploy trên Lambda/serverless.

**3. Privacy / Decree 13:** Với data người dùng Việt Nam, Nghị định 13/2023/NĐ-CP yêu cầu data cá nhân được lưu trong lãnh thổ VN hoặc được consent rõ ràng. Trong design này, dùng Qdrant self-hosted thay vì Qdrant Cloud để tránh data crossing border mặc định.

---

## Limitations của POC này

- **Privacy isolation:** Hiện filter bằng `user_id` payload — không có encryption per-user. Production cần per-user Qdrant collection hoặc encryption at rest.
- **Memory CRUD:** Không có delete/update memory. User không thể "quên" một ký ức cụ thể.
- **BM25 rebuild:** Mỗi lần `remember()` gọi, BM25 index rebuild từ đầu — O(n) per insert. Production cần incremental BM25 hoặc Elasticsearch.
- **No LLM call:** `recall()` chỉ trả context string, không gọi LLM thật. Production cần integrate với Claude API.
- **Single-node:** Qdrant in-memory không persist khi restart. Production cần Qdrant server với WAL.

---

## Vibe Coding Log

**Prompt hiệu quả nhất:** "Implement `recall()` following the exact RRF pattern from NB2 `search_hybrid()`, but filter Qdrant by `user_id` payload, and prepend Feast online features to the result. Return a formatted context string, not raw hits."

**Prompt fail:** "Build an AI memory system" — quá rộng, AI generate boilerplate generic không fit với Feast schema đã có sẵn. Cần spec rõ entity names, feature view names, và exact return format.

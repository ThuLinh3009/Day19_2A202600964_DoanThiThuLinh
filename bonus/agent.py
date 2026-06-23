"""HybridMemoryAgent — kết hợp Qdrant episodic memory + Feast user profile.

Architecture decision: episodic memory real-time (push to Qdrant on remember()),
feature store batch-refreshed (Feast SQLite, read from existing lab19 registry).

Run: python bonus/agent.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add repo root to path so imports work regardless of cwd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import time
from dataclasses import dataclass, field

from fastembed import TextEmbedding
from feast import FeatureStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, FieldCondition, MatchValue, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
COLLECTION = "episodic_memory"
FEAST_DIR = ROOT / "app" / "feast_repo"

PROFILE_FEATURES = [
    "user_profile_features:reading_speed_wpm",
    "user_profile_features:preferred_language",
    "user_profile_features:topic_affinity",
    "query_velocity_features:queries_last_hour",
    "query_velocity_features:distinct_topics_24h",
]


@dataclass
class Memory:
    text: str
    user_id: str
    point_id: int


class HybridMemoryAgent:
    """Minimal POC: hybrid search over episodic memories + Feast user profile."""

    def __init__(self) -> None:
        print("[agent] Loading embedding model...")
        self._embedder = TextEmbedding(model_name=EMBED_MODEL)

        self._client = QdrantClient(":memory:")
        self._client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )

        # Per-user memory lists for BM25 (rebuilt on each recall — POC tradeoff)
        self._memories: dict[str, list[Memory]] = {}
        self._next_id: int = 0

        # Feast feature store (reads from lab19 SQLite online store)
        try:
            self._fs = FeatureStore(repo_path=str(FEAST_DIR))
        except Exception:
            self._fs = None  # Feast not initialized yet — demo will skip profile

        print("[agent] Ready.")

    # ── Public API ───────────────────────────────────────────────────────

    def remember(self, text: str, user_id: str = "u_001") -> None:
        """Add a new episodic memory for this user.

        Chunking strategy: treat each `remember()` call as one chunk (per-message).
        Max ~256 tokens enforced by caller — see ARCHITECTURE.md decision 1.
        """
        vec = next(self._embedder.embed([text])).tolist()
        point_id = self._next_id
        self._next_id += 1

        self._client.upsert(
            collection_name=COLLECTION,
            points=[PointStruct(
                id=point_id,
                vector=vec,
                payload={"user_id": user_id, "text": text},
            )],
        )

        mem = Memory(text=text, user_id=user_id, point_id=point_id)
        self._memories.setdefault(user_id, []).append(mem)

    def recall(self, query: str, user_id: str = "u_001", top_k: int = 3) -> str:
        """Retrieve top-K memories + user profile → assembled context string.

        Steps:
          1. Feast online lookup for user profile + recent activity.
          2. Hybrid search (BM25 + vector + RRF k=60) filtered by user_id.
          3. Assemble context string for LLM consumption.
        """
        profile = self._get_profile(user_id)
        memories = self._hybrid_search(query, user_id, top_k)
        return self._assemble_context(query, user_id, profile, memories)

    # ── Internal ─────────────────────────────────────────────────────────

    def _get_profile(self, user_id: str) -> dict:
        """Fetch latest user profile + activity from Feast online store."""
        defaults = {
            "reading_speed_wpm": None,
            "preferred_language": None,
            "topic_affinity": None,
            "queries_last_hour": 0,
            "distinct_topics_24h": 0,
        }
        if self._fs is None:
            return defaults
        try:
            result = self._fs.get_online_features(
                features=PROFILE_FEATURES,
                entity_rows=[{"user_id": user_id}],
            ).to_dict()
            for k in defaults:
                val = result.get(k, [None])[0]
                defaults[k] = val
        except Exception:
            pass
        return defaults

    def _hybrid_search(self, query: str, user_id: str, top_k: int) -> list[str]:
        """BM25 + vector search + RRF fusion, filtered to user_id."""
        user_mems = self._memories.get(user_id, [])
        if not user_mems:
            return []

        depth = max(top_k * 5, 10)

        # BM25 over this user's memories (rebuild — POC tradeoff, see ARCHITECTURE.md)
        tokenized = [m.text.lower().split() for m in user_mems]
        bm25 = BM25Okapi(tokenized)
        bm25_scores = bm25.get_scores(query.lower().split())
        kw_ranked = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])[:depth]
        kw_texts = [user_mems[i].text for i in kw_ranked]

        # Vector search filtered by user_id
        q_vec = next(self._embedder.embed([query])).tolist()
        hits = self._client.query_points(
            collection_name=COLLECTION,
            query=q_vec,
            query_filter=Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            ),
            limit=depth,
        ).points
        sem_texts = [h.payload["text"] for h in hits]

        # RRF fusion (k=60, rank 1-based — same formula as NB2)
        rrf: dict[str, float] = {}
        for rank, text in enumerate(kw_texts, start=1):
            rrf[text] = rrf.get(text, 0.0) + 1.0 / (60 + rank)
        for rank, text in enumerate(sem_texts, start=1):
            rrf[text] = rrf.get(text, 0.0) + 1.0 / (60 + rank)

        top = sorted(rrf.items(), key=lambda kv: -kv[1])[:top_k]
        return [text for text, _ in top]

    def _assemble_context(
        self,
        query: str,
        user_id: str,
        profile: dict,
        memories: list[str],
    ) -> str:
        """Format profile + memories into a context string for LLM."""
        lines = [f"=== Context for {user_id} | Query: {query!r} ==="]

        # Profile section
        if profile.get("topic_affinity"):
            lines.append(
                f"User profile: thích {profile['topic_affinity']}, "
                f"đọc {profile['reading_speed_wpm']} wpm, "
                f"ngôn ngữ ưu tiên: {profile['preferred_language']}."
            )
        # Activity section
        qph = profile.get("queries_last_hour") or 0
        if qph:
            lines.append(f"Recent activity: {qph} queries trong giờ qua, "
                         f"{profile.get('distinct_topics_24h', 0)} chủ đề khác nhau/24h.")

        # Episodic memory section
        if memories:
            lines.append(f"Top {len(memories)} memories:")
            for i, mem in enumerate(memories, 1):
                lines.append(f"  [{i}] {mem[:120]}{'...' if len(mem) > 120 else ''}")
        else:
            lines.append("(Chưa có episodic memory nào cho user này.)")

        return "\n".join(lines)


if __name__ == "__main__":
    agent = HybridMemoryAgent()

    print("\n--- Test remember ---")
    agent.remember("Kubernetes cluster tự động scale bằng HPA và KEDA.", "u_001")
    agent.remember("Feast feature store hỗ trợ SQLite online store cho môi trường lite.", "u_001")
    agent.remember("RRF k=60 là standard trong hybrid search, rank bắt đầu từ 1.", "u_001")

    print("\n--- Test recall ---")
    ctx = agent.recall("Tôi đã đọc gì về Kubernetes?", "u_001")
    print(ctx)

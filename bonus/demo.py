"""Demo — HybridMemoryAgent với 5 queries minh hoạ.

Chạy: python bonus/demo.py
Exit 0 nếu tất cả queries thành công.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bonus.agent import HybridMemoryAgent


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def run_query(agent: HybridMemoryAgent, label: str, query: str, user_id: str = "u_001") -> None:
    print(f"\n[{label}] Query: {query!r}")
    print("-" * 50)
    ctx = agent.recall(query, user_id=user_id)
    print(ctx)


def main() -> None:
    print("HybridMemoryAgent — Demo 5 Queries")
    print("Stack: fastembed + Qdrant in-memory + RRF k=60 + Feast SQLite\n")

    agent = HybridMemoryAgent()

    # ── Seed episodic memories cho u_001 ────────────────────────────────
    section("Seeding episodic memories cho u_001")
    memories = [
        "Kubernetes HPA tự động scale pod dựa trên CPU/memory metrics.",
        "KEDA mở rộng HPA với custom metrics như queue length hay Kafka lag.",
        "Kubernetes cluster cần resource request/limit để scheduler hoạt động đúng.",
        "Cloud computing cho phép tự động mở rộng hạ tầng theo lưu lượng người dùng.",
        "AWS Auto Scaling Group kết hợp CloudWatch alarm để scale EC2 instance.",
        "Feast feature store hỗ trợ SQLite online store trong môi trường lite, không cần Redis.",
        "Hybrid search RRF k=60 kết hợp BM25 keyword và vector semantic search.",
        "Cloud security yêu cầu IAM policy least-privilege và network segmentation.",
        "Zero-trust security model: không tin tưởng bất kỳ traffic nào dù trong internal network.",
        "Data lakehouse kết hợp data lake và data warehouse bằng open table format như Delta/Iceberg.",
    ]
    for mem in memories:
        agent.remember(mem, user_id="u_001")
    print(f"  Đã thêm {len(memories)} memories cho u_001.")

    # ── 5 Queries ────────────────────────────────────────────────────────
    section("Query 1 — Vector hit: hỏi về nội dung cụ thể đã đọc")
    run_query(
        agent,
        label="Q1",
        query="Tôi đã đọc gì về Kubernetes?",
        user_id="u_001",
    )

    section("Query 2 — Cần profile context: recommend đọc gì tiếp")
    run_query(
        agent,
        label="Q2",
        query="Recommend tôi đọc tài liệu gì tiếp theo?",
        user_id="u_001",
    )

    section("Query 3 — Cần fresh activity: user đang quan tâm gì gần đây")
    run_query(
        agent,
        label="Q3",
        query="Tôi đang quan tâm gì gần đây?",
        user_id="u_001",
    )

    section("Query 4 — Paraphrase (vector wins): không dùng exact keyword")
    run_query(
        agent,
        label="Q4",
        query="Tài liệu về tự động mở rộng hạ tầng theo traffic?",
        user_id="u_001",
    )

    section("Query 5 — Mixed hybrid + profile: cần cả episodic lẫn profile")
    run_query(
        agent,
        label="Q5",
        query="Cho tôi summary về cloud security và best practices?",
        user_id="u_001",
    )

    print(f"\n{'='*60}")
    print("  Demo hoàn thành — tất cả 5 queries thành công.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
    sys.exit(0)

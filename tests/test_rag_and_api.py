"""Automated pytest suite for Hybrid RAG retrieval and FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import DATA_PATH
from app.main import app
from app.rag import HybridRetriever, build_contextual_query


def test_corpus_loads_and_chunks() -> None:
    retriever = HybridRetriever(DATA_PATH)
    assert len(retriever.documents) >= 20
    assert len(retriever.chunks) >= len(retriever.documents)


def test_hybrid_retrieval_finds_relevant_sources() -> None:
    retriever = HybridRetriever(DATA_PATH)

    sep_results = retriever.retrieve("moment of anguish separation Malaysia 1965", top_k=3)
    assert sep_results
    assert sep_results[0].chunk.doc_id == "lky-1965-separation-press-conference"

    geo_results = retriever.retrieve("China United States co-equal superpower liberal democracy", top_k=3)
    assert any(r.chunk.doc_id == "lky-geopolitics-us-china-equilibrium" for r in geo_results)

    life_results = retriever.retrieve("Life is better short healthy and full smoking exercise", top_k=3)
    assert any(r.chunk.doc_id == "lky-discipline-smoking-health-aging" for r in life_results)

    oos_results = retriever.retrieve("What is your step-by-step recipe for chicken rice?", top_k=3, enforce_threshold=True)
    assert oos_results == []


def test_contextual_query_augments_short_followups() -> None:
    history = [{"role": "user", "content": "Tell me about Singapore water security"}]
    augmented = build_contextual_query("What about NEWater?", history)
    assert "water security" in augmented.lower()
    assert "newater" in augmented.lower()


def test_fastapi_endpoints_and_fallback_chat() -> None:
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["status"] == "ok"
        assert h_json["documents"] >= 20

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        portrait_resp = client.get("/static/lky-portrait.jpg")
        assert portrait_resp.status_code == 200

        sources = client.get("/api/sources")
        assert sources.status_code == 200
        assert len(sources.json()["sources"]) >= 20

        examples = client.get("/api/examples")
        assert examples.status_code == 200
        assert len(examples.json()["examples"]) >= 4

        chat_resp = client.post(
            "/api/chat",
            json={
                "message": "Why was meritocracy essential for Singapore?",
                "provider": "fallback",
                "top_k": 3,
            },
        )
        assert chat_resp.status_code == 200
        payload = chat_resp.json()
        assert payload["mode"] == "archive_fallback"
        assert len(payload["sources"]) == 3
        assert "[1]" in payload["answer"]
        assert payload["grounding_overlap"] > 0.1

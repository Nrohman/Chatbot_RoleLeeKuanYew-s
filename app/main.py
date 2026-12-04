"""FastAPI server for the 'What Would Lee Kuan Yew Do?' RAG Chatbot."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    DATA_PATH,
    EVAL_REPORT_PATH,
    STATIC_DIR,
    get_settings,
    resolve_provider,
)
from app.llm import close_http_client, generate_lky_response
from app.rag import HybridRetriever, build_contextual_query, compute_lexical_overlap


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=8)
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    temperature: float = Field(default=0.4, ge=0.0, le=1.2)


class SourceItem(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    source_type: str
    year: int
    reference: str
    topics: list[str]
    excerpt: str
    rrf_score: float
    bm25_score: float
    tfidf_score: float


class ChatResponse(BaseModel):
    answer: str
    provider: str
    model: str
    mode: str
    latency_ms: int
    grounding_overlap: float
    archive_matched: bool = True
    warning: str | None = None
    sources: list[SourceItem]


EXAMPLE_PROMPTS = [
    {
        "category": "Geopolitics",
        "question": "How should a small nation navigate growing rivalry between the United States and China?",
    },
    {
        "category": "History",
        "question": "What went through your mind on August 9, 1965, when Singapore separated from Malaysia?",
    },
    {
        "category": "Governance",
        "question": "Why did you believe strict anti-corruption and meritocracy were non-negotiable for survival?",
    },
    {
        "category": "Life & Discipline",
        "question": "What advice would you give to a young person feeling complacent or lacking direction in life?",
    },
    {
        "category": "Modern Tech (Extrapolation)",
        "question": "How would you govern rapid AI disruption and protect jobs without slowing innovation?",
    },
    {
        "category": "Culture & Society",
        "question": "Why did you push back against Western hyper-individualism in your Foreign Affairs interview?",
    },
]

retriever: HybridRetriever | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global retriever
    retriever = HybridRetriever(DATA_PATH)
    yield
    await close_http_client()


app = FastAPI(
    title="What Would Lee Kuan Yew Do? — RAG Chatbot",
    description="Grounded conversational AI trained on Lee Kuan Yew's speeches, memoirs, and interviews.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_retriever() -> HybridRetriever:
    global retriever
    if retriever is None:
        retriever = HybridRetriever(DATA_PATH)
    return retriever


@app.get("/")
@app.get("/api/index", include_in_schema=False)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(index_file)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    settings = get_settings()
    active_retriever = get_retriever()
    resolved = resolve_provider(settings)
    return {
        "status": "ok",
        "documents": len(active_retriever.documents),
        "chunks": len(active_retriever.chunks),
        "default_provider": resolved,
        "configured_providers": {
            "gemini": bool(settings.gemini_api_key),
            "groq": bool(settings.groq_api_key),
            "openai": bool(settings.openai_api_key),
            "ollama": True,
        },
    }


@app.get("/api/sources")
async def list_sources() -> dict[str, Any]:
    active_retriever = get_retriever()
    return {"sources": active_retriever.list_sources()}


@app.get("/api/examples")
async def list_examples() -> dict[str, Any]:
    return {"examples": EXAMPLE_PROMPTS}


@app.get("/api/eval-report")
async def get_eval_report() -> dict[str, Any]:
    if not EVAL_REPORT_PATH.exists():
        return {"available": False, "report": None}
    with EVAL_REPORT_PATH.open("r", encoding="utf-8") as f:
        return {"available": True, "report": json.load(f)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    started = time.perf_counter()
    settings = get_settings()
    active_retriever = get_retriever()

    history_dicts = [t.model_dump() for t in req.history]
    search_query = build_contextual_query(req.message, history_dicts)
    retrieved = active_retriever.retrieve(
        search_query, top_k=req.top_k, enforce_threshold=True
    )

    llm_resp = await generate_lky_response(
        question=req.message,
        retrieved=retrieved,
        settings=settings,
        history=history_dicts,
        requested_provider=req.provider,
        requested_model=req.model,
        override_api_key=req.api_key,
        temperature=req.temperature,
    )

    combined_context = " ".join(item.chunk.text for item in retrieved)
    overlap = compute_lexical_overlap(llm_resp.answer, combined_context)
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    sources = [
        SourceItem(
            rank=idx,
            chunk_id=item.chunk.chunk_id,
            doc_id=item.chunk.doc_id,
            title=item.chunk.title,
            source_type=item.chunk.source_type,
            year=item.chunk.year,
            reference=item.chunk.reference,
            topics=item.chunk.topics,
            excerpt=item.chunk.text,
            rrf_score=item.rrf_score,
            bm25_score=item.bm25_score,
            tfidf_score=item.tfidf_score,
        )
        for idx, item in enumerate(retrieved, start=1)
    ]

    return ChatResponse(
        answer=llm_resp.answer,
        provider=llm_resp.provider,
        model=llm_resp.model,
        mode=llm_resp.mode,
        latency_ms=elapsed_ms,
        grounding_overlap=overlap,
        archive_matched=bool(retrieved),
        warning=llm_resp.warning,
        sources=sources,
    )

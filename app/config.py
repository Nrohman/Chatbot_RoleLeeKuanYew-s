"""Application configuration and provider resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "lky_corpus.json"
EVAL_DATASET_PATH = BASE_DIR / "eval" / "eval_dataset.json"
EVAL_REPORT_PATH = BASE_DIR / "eval" / "eval_report.json"
STATIC_DIR = BASE_DIR / "static"

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    groq_api_key: str
    groq_model: str
    openai_api_key: str
    openai_base_url: str
    openai_model: str
    ollama_base_url: str
    ollama_model: str
    enable_api_embeddings: bool
    port: int


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
        enable_api_embeddings=os.getenv("ENABLE_API_EMBEDDINGS", "false").strip().lower() == "true",
        port=int(os.getenv("PORT") or "8000"),
    )


def resolve_provider(
    settings: Settings,
    requested_provider: str | None = None,
    override_api_key: str | None = None,
) -> str:
    """Choose active LLM provider based on request override, env config, and available keys."""
    provider = (requested_provider or settings.llm_provider or "auto").strip().lower()
    if provider != "auto":
        return provider

    if override_api_key:
        key = override_api_key.strip()
        if key.startswith("AIza"):
            return "gemini"
        if key.startswith("gsk_"):
            return "groq"
        if key.startswith("sk-"):
            return "openai"

    if settings.gemini_api_key:
        return "gemini"
    if settings.groq_api_key:
        return "groq"
    if settings.openai_api_key:
        return "openai"
    return "fallback"

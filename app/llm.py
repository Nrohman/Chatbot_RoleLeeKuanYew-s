"""Multi-provider async LLM client with persistent HTTP connection pooling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings, resolve_provider
from app.persona import LKY_SYSTEM_PROMPT, build_user_prompt
from app.rag import RetrievedChunk

_http_client: httpx.AsyncClient | None = None
_http_loop: asyncio.AbstractEventLoop | None = None


def get_http_client() -> httpx.AsyncClient:
    """Reuse an AsyncClient within the active event loop (safe across serverless loops)."""
    global _http_client, _http_loop
    current_loop = asyncio.get_running_loop()
    if (
        _http_client is None
        or _http_client.is_closed
        or _http_loop is not current_loop
    ):
        _http_client = httpx.AsyncClient(
            timeout=45.0,
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
        )
        _http_loop = current_loop
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
        _http_client = None


@dataclass
class LLMResponse:
    answer: str
    provider: str
    model: str
    mode: str  # "llm" or "archive_fallback"
    warning: str | None = None


def build_archive_fallback_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Synthesize a clean grounded response when no external/local LLM key is active."""
    if not retrieved:
        return (
            "I do not comment on matters outside the historical record without factual basis. "
            "No passage in the curated Lee Kuan Yew archive (1965–2013) cleared the relevance threshold for this query. "
            "Ask about geopolitics, Singapore's history, governance, economics, education, or life philosophy."
        )

    lead = retrieved[0]
    parts = [
        f"Look closely at the historical record rather than abstract theory. On \"{question}\", "
        f"my position is anchored in {lead.chunk.title} ({lead.chunk.year}) [1]:",
        f"\n{lead.chunk.text}",
    ]
    if len(retrieved) > 1:
        second = retrieved[1]
        parts.append(
            f"\nIn addition, weigh the lesson from {second.chunk.title} ({second.chunk.year}) [2]:\n"
            f"{second.chunk.text}"
        )
    parts.append(
        "\n\n*(Archive Synthesis Mode — add a free Gemini or Groq key in Settings for live conversational synthesis.)*"
    )
    return "\n".join(parts)


async def _call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    history: list[dict[str, str]],
    temperature: float,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    contents: list[dict[str, Any]] = []
    for msg in history[-6:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = msg.get("content", "").strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 900},
    }
    client = get_http_client()
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()

    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts).strip()


async def _call_openai_compatible(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    history: list[dict[str, str]],
    temperature: float,
) -> str:
    url = f"{base_url}/chat/completions"
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-6:]:
        role = msg.get("role", "user")
        if role in ("user", "assistant") and msg.get("content", "").strip():
            messages.append({"role": role, "content": msg["content"].strip()})
    messages.append({"role": "user", "content": user_prompt})

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": 900}
    client = get_http_client()
    resp = await client.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


async def _call_ollama(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    history: list[dict[str, str]],
    temperature: float,
) -> str:
    url = f"{base_url}/api/chat"
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-6:]:
        role = msg.get("role", "user")
        if role in ("user", "assistant") and msg.get("content", "").strip():
            messages.append({"role": role, "content": msg["content"].strip()})
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    client = get_http_client()
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"].strip()


async def generate_lky_response(
    question: str,
    retrieved: list[RetrievedChunk],
    settings: Settings,
    history: list[dict[str, str]] | None = None,
    requested_provider: str | None = None,
    requested_model: str | None = None,
    override_api_key: str | None = None,
    temperature: float = 0.4,
) -> LLMResponse:
    """Generate a grounded Lee Kuan Yew response using the selected provider or safe fallback."""
    history = history or []
    provider = resolve_provider(settings, requested_provider, override_api_key)
    user_prompt = build_user_prompt(question, retrieved)

    if provider == "fallback":
        return LLMResponse(
            answer=build_archive_fallback_answer(question, retrieved),
            provider="archive-fallback",
            model="extractive-rag",
            mode="archive_fallback",
        )

    try:
        if provider == "gemini":
            key = (override_api_key or settings.gemini_api_key).strip()
            if not key:
                raise ValueError("Missing Gemini API key.")
            model = (requested_model or settings.gemini_model).strip()
            text = await _call_gemini(key, model, LKY_SYSTEM_PROMPT, user_prompt, history, temperature)
            return LLMResponse(answer=text, provider="gemini", model=model, mode="llm")

        if provider == "groq":
            key = (override_api_key or settings.groq_api_key).strip()
            if not key:
                raise ValueError("Missing Groq API key.")
            model = (requested_model or settings.groq_model).strip()
            text = await _call_openai_compatible(
                "https://api.groq.com/openai/v1",
                key,
                model,
                LKY_SYSTEM_PROMPT,
                user_prompt,
                history,
                temperature,
            )
            return LLMResponse(answer=text, provider="groq", model=model, mode="llm")

        if provider == "openai":
            key = (override_api_key or settings.openai_api_key).strip()
            if not key:
                raise ValueError("Missing OpenAI API key.")
            model = (requested_model or settings.openai_model).strip()
            text = await _call_openai_compatible(
                settings.openai_base_url,
                key,
                model,
                LKY_SYSTEM_PROMPT,
                user_prompt,
                history,
                temperature,
            )
            return LLMResponse(answer=text, provider="openai", model=model, mode="llm")

        if provider == "ollama":
            model = (requested_model or settings.ollama_model).strip()
            text = await _call_ollama(
                settings.ollama_base_url,
                model,
                LKY_SYSTEM_PROMPT,
                user_prompt,
                history,
                temperature,
            )
            return LLMResponse(answer=text, provider="ollama", model=model, mode="llm")

        raise ValueError(f"Unsupported provider: {provider}")

    except Exception as exc:  # noqa: BLE001
        fallback_text = build_archive_fallback_answer(question, retrieved)
        return LLMResponse(
            answer=fallback_text,
            provider=f"{provider} (fallback)",
            model="extractive-rag",
            mode="archive_fallback",
            warning=f"Provider '{provider}' unavailable ({exc}). Returned grounded archive synthesis.",
        )


async def generate_judge_completion(
    prompt: str,
    settings: Settings,
    provider_override: str | None = None,
) -> tuple[str, str]:
    """Helper used by the evaluation suite for optional LLM-as-a-Judge scoring."""
    provider = resolve_provider(settings, provider_override)
    judge_sys = "You are a strict, objective RAG & Persona evaluation judge. Return valid JSON only."
    if provider == "gemini" and settings.gemini_api_key:
        text = await _call_gemini(settings.gemini_api_key, settings.gemini_model, judge_sys, prompt, [], 0.0)
        return text, f"gemini:{settings.gemini_model}"
    if provider == "groq" and settings.groq_api_key:
        text = await _call_openai_compatible(
            "https://api.groq.com/openai/v1", settings.groq_api_key, settings.groq_model, judge_sys, prompt, [], 0.0
        )
        return text, f"groq:{settings.groq_model}"
    if provider == "openai" and settings.openai_api_key:
        text = await _call_openai_compatible(
            settings.openai_base_url, settings.openai_api_key, settings.openai_model, judge_sys, prompt, [], 0.0
        )
        return text, f"openai:{settings.openai_model}"
    if provider == "ollama":
        text = await _call_ollama(settings.ollama_base_url, settings.ollama_model, judge_sys, prompt, [], 0.0)
        return text, f"ollama:{settings.ollama_model}"
    raise RuntimeError("No active LLM provider available for LLM-as-a-Judge.")

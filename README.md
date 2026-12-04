---
title: What Would Lee Kuan Yew Do
emoji: 🦁
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Grounded RAG chatbot trained on Lee Kuan Yew's speeches & memoirs
---

# What Would Lee Kuan Yew Do?

A fast, lightweight RAG chatbot grounded in **Lee Kuan Yew's speeches, memoirs, and interviews (1965–2013)**. Built for **low-spec computers** (zero PyTorch/GPU, <100 MB RAM) and **free cloud hosting**.

## How It Works

```mermaid
flowchart LR
    Q[User Question] --> EXP[Concept Expansion + Context]
    EXP --> BM25[BM25]
    EXP --> TFIDF[Word + Char TF-IDF]
    BM25 --> RRF[Weighted RRF Fusion]
    TFIDF --> RRF
    RRF --> LLM[Gemini / Groq / OpenAI / Ollama / Fallback]
    LLM --> UI[Cited LKY Response]
```

- **Corpus (`data/lky_corpus.json`)**: 20 primary sources (*1965 Separation Press Conference*, *The Singapore Story*, *From Third World to First*, *Foreign Affairs* 1994, *Hard Truths*, *One Man's View of the World*, National Day Rallies).
- **Pure-Python Hybrid RAG (`app/rag.py`)**: Zero-dependency (`no numpy/scipy/torch`) `PureBM25` + sparse L2-normalized Word `(1,2)` & Char `(3,5)` TF-IDF dot product fused via weighted Reciprocal Rank Fusion (`0.85` BM25 + `1.25` TF-IDF), plus a dual-signal relevance guardrail (`BM25 >= 3.4` & `TF-IDF >= 0.070`) for out-of-scope abstention.
- **Persistent HTTP Pooling (`app/llm.py`)**: Reuses a single `httpx.AsyncClient` connection pool for low-latency Gemini, Groq, OpenAI, or Ollama calls, with an offline **Archive Synthesis Fallback** when no key is set.
- **Clean 2-Pane UI (`static/`)**: Civic Ivory / Imperial Crimson / Deep Navy theme with custom editorial portrait (`static/lky-portrait.jpg`), SVG category icons, clickable `[1]` citations, inline expandable sources, and Markdown export.

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt

# Optional: add a free GEMINI_API_KEY or GROQ_API_KEY in .env
cp .env.example .env

uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Free Public Demo Deployment (No Credit Card Required)

- **Vercel Hobby Plan (Recommended — No Credit Card, No Sleep)**:
  1. Sign up/login at [vercel.com](https://vercel.com) with GitHub.
  2. **Add New → Project** → import this repo (`vercel.json` + `api/index.py` are preconfigured).
  3. Add Environment Variable `GEMINI_API_KEY` or `GROQ_API_KEY` and click **Deploy**.
- **Hugging Face Spaces / Render**: `Dockerfile` (`port 7860`) and `render.yaml` are also included.

## Evaluation Summary (`eval/run_eval.py`)

Tested on **30 queries** (**15 Standard** + **10 Hard Zero-Keyword Paraphrase** without test-set synonym tuning + **5 Out-of-Scope Negative Controls**):

|         Split & Retriever           |   Hit@1    |    Hit@3   |   Hit@5    |  Recall@5  |     MRR    |
|-------------------------------------|------------|------------|------------|------------|------------|
| **Overall (n=25) — Hybrid RRF**     | **88.00%** | **92.00%** | **92.00%** | **86.67%** | **0.9000** |
| **Hard Split (n=10) — Hybrid RRF**  | **70.00%** | **80.00%** | **80.00%** | **70.00%** | **0.7500** |
| Hard Split (n=10) — TF-IDF Only     | 70.00%     | 80.00%     | 90.00%     | 80.00%     | 0.7700     |
| Hard Split (n=10) — BM25 Only       | 70.00%     | 70.00%     | 80.00%     | 70.00%     | 0.7250     |
| Standard Split (n=15) — Hybrid RRF  | 100.00%    | 100.00%    | 100.00%    | 97.78%     | 1.0000     |

- **Out-of-Scope Guardrail (n=5 negative controls)**: `100%` abstention rate (`1.0`) with `100%` in-domain pass rate (`1.0`).
- **Generation Baseline (`archive_fallback`, n=25)**: `58.6%` Concept Coverage, `60.94%` Lexical Grounding Overlap.
- Run `pytest -v` and `python -m eval.run_eval --llm-judge` (when an API key is configured).

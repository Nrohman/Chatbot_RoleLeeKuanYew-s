# Challenge Submission Guide — Section 3: "What Would Lee Kuan Yew Do?"

Before submitting:
1. Verify `https://github.com/Nrohman/Chatbot_RoleLeeKuanYew-s` opens cleanly in an **Incognito / Signed Out** browser window (visibility = Public).
2. Deploy to **Hugging Face Spaces (Docker)** or **Render** (see `README.md`), then replace `<YOUR-PUBLIC-DEMO-URL>` below.

---

## Field 1: Lee Kuan Yew Chatbot Implementation *

**Live Demo:** `<YOUR-PUBLIC-DEMO-URL>`

I built **"What Would Lee Kuan Yew Do?"**, a lightweight, archive-grounded RAG chatbot powered by **FastAPI**, **Hybrid RAG (BM25 + TF-IDF Sparse Dot + Concept Expansion + Weighted RRF)**, and a multi-provider LLM router (**Google Gemini / Groq / OpenAI / Ollama / Zero-Compute Archive Fallback**).

The clean 2-pane web interface displays Lee Kuan Yew's cited answers (`[1]`, `[2]`) with inline expandable primary sources, one-click topic starters, a primary-archive & eval modal, and Markdown transcript export.

### Sample Exchanges

**1. Geopolitics (US–China & Small States)**
> **User:** *How should a small country navigate US-China rivalry?*
> **LKY:** International relations are governed by national interest, not sentiment [1]. China intends to share this century as a co-equal with the US, while America retains unmatched capacity for innovation [2]. A small nation must maintain credible defense, anchor stability via ASEAN, and remain an indispensable trade and legal hub so major powers have a stake in its survival [1].

**2. Life Philosophy & Discipline**
> **User:** *What advice do you have on discipline, health, aging, and purpose?*
> **LKY:** *"Life is better short, healthy and full than long, unhealthy and dismal."* [1] Break bad habits cold turkey, exercise daily, and never sink into comfortable stagnation: *"The human being needs a challenge... Keep yourself interested, have a challenge."* [2]

**3. Modern Extrapolation (Artificial Intelligence)**
> **User:** *How would you govern rapid AI disruption without slowing innovation?*
> **LKY:** I did not govern in the AI era, so I will not invent historical quotes. Yet the logic is unchanged: necessity breeds innovation [1]. Never subsidize uncompetitive industries—keep markets open, uphold rule of law, attract global talent, and retrain workers relentlessly [2].

---

## Field 2: Repository/Workflow Links

https://github.com/Nrohman/Chatbot_RoleLeeKuanYew-s

---

## Field 3: Technical Approach & Implementation Notes

- **Data Sources (`data/lky_corpus.json`)**: 20 curated primary sources (1965–2013) covering the 1965 Separation Press Conference, *The Singapore Story*, *From Third World to First*, *Foreign Affairs* (1994), *Hard Truths*, *One Man's View of the World*, and National Day Rallies, split into paragraph-aware overlapping chunks (`max_words=160`, `overlap=35`).
- **Pure-Python Hybrid RAG (`app/rag.py`)**: Zero-dependency Pure-Python `PureBM25` + L2-normalized Word `(1,2)` + Char `(3,5)` TF-IDF sparse dot products, weighted Reciprocal Rank Fusion (`0.85` BM25 + `1.25` TF-IDF + bounded topic prior), and a dual-signal relevance guardrail (`BM25 >= 3.4` and `TF-IDF >= 0.070`) for out-of-scope abstention.
- **Efficiency & Model Routing (`app/llm.py`)**: Ultra-lightweight (<15 MB total bundle, zero PyTorch/NumPy/SciPy), persistent `httpx.AsyncClient` connection pooling, GZip compression, and automatic routing across Gemini (`gemini-2.5-flash`), Groq (`llama-3.3-70b-versatile`), OpenAI, Ollama, or deterministic Archive Fallback.
- **Evaluation (`eval/run_eval.py`)**: Tested across **30 queries** (**15 Standard** + **10 Hard Zero-Keyword Paraphrase** without test-set synonym tuning + **5 Out-of-Scope Negative Controls**):
  - **Overall In-Domain (n=25) — Hybrid RRF**: `Hit@1 = 88.0%`, `Hit@3 = 92.0%`, `Hit@5 = 92.0%`, `Recall@5 = 86.67%`, `MRR = 0.900`
  - **Hard Paraphrase Split (n=10) — Hybrid RRF**: `Hit@1 = 70.0%`, `Hit@3 = 80.0%`, `Hit@5 = 80.0%`, `MRR = 0.750` (outperforming BM25-only `MRR = 0.725`)
  - **Out-of-Scope Guardrail (n=5)**: `100%` abstention rate (`1.0`) with `100%` in-domain pass rate (`1.0`), `58.6%` fallback concept coverage, and `4/4` passing `pytest` integration tests. Optional `--llm-judge` scores live LLM outputs across `persona_fidelity`, `groundedness`, `pragmatic_depth`, and `clarity`.

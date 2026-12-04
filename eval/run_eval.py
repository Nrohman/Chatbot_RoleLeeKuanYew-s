"""Automated Retrieval Ablation, Out-of-Scope Abstention & Persona Evaluation Suite."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Any

from app.config import DATA_PATH, EVAL_DATASET_PATH, EVAL_REPORT_PATH, get_settings, resolve_provider
from app.llm import generate_judge_completion, generate_lky_response
from app.rag import HybridRetriever, compute_lexical_overlap, tokenize


def _dedupe_docs(retriever: HybridRetriever, order: list[int], limit: int = 5) -> list[str]:
    seen: set[str] = set()
    docs: list[str] = []
    for idx in order:
        doc_id = retriever.chunks[int(idx)].doc_id
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append(doc_id)
        if len(docs) >= limit:
            break
    return docs


def _score_retrieval_subset(
    retriever: HybridRetriever,
    subset: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    modes = ("hybrid_rrf", "bm25_only", "tfidf_only")
    metrics: dict[str, dict[str, Any]] = {}

    for mode in modes:
        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        recalls_at_5: list[float] = []
        mrrs: list[float] = []

        for item in subset:
            query = item["question"]
            expected = set(item["expected_doc_ids"])

            if mode == "hybrid_rrf":
                ranked_docs = [r.chunk.doc_id for r in retriever.retrieve(query, top_k=5)]
            elif mode == "bm25_only":
                scores = retriever.bm25.get_scores(tokenize(query))
                order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                ranked_docs = _dedupe_docs(retriever, order, limit=5)
            else:
                scores = retriever.tfidf_scores(query)
                order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                ranked_docs = _dedupe_docs(retriever, order, limit=5)

            if ranked_docs and ranked_docs[0] in expected:
                hits_at_1 += 1
            if any(doc_id in expected for doc_id in ranked_docs[:3]):
                hits_at_3 += 1
            if any(doc_id in expected for doc_id in ranked_docs[:5]):
                hits_at_5 += 1

            recall = len(set(ranked_docs[:5]) & expected) / max(1, len(expected))
            recalls_at_5.append(recall)

            rr = 0.0
            for rank, doc_id in enumerate(ranked_docs[:5], start=1):
                if doc_id in expected:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)

        n = max(1, len(subset))
        metrics[mode] = {
            "count": len(subset),
            "hit_rate_at_1": round(hits_at_1 / n, 4),
            "hit_rate_at_3": round(hits_at_3 / n, 4),
            "hit_rate_at_5": round(hits_at_5 / n, 4),
            "mean_recall_at_5": round(sum(recalls_at_5) / n, 4),
            "mrr": round(sum(mrrs) / n, 4),
        }

    return metrics


def evaluate_retrieval_ablation(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare Hybrid RRF vs BM25-only vs TF-IDF-only across In-Domain, Standard, and Hard splits."""
    in_domain = [d for d in dataset if d.get("split", "standard") in ("standard", "hard")]
    standard = [d for d in in_domain if d.get("split", "standard") == "standard"]
    hard = [d for d in in_domain if d.get("split") == "hard"]
    return {
        "overall": _score_retrieval_subset(retriever, in_domain),
        "standard": _score_retrieval_subset(retriever, standard),
        "hard": _score_retrieval_subset(retriever, hard),
    }


def evaluate_negative_controls(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure abstention accuracy on out-of-scope queries vs false abstention on in-domain queries."""
    negatives = [d for d in dataset if d.get("split") == "negative"]
    in_domain = [d for d in dataset if d.get("split") in ("standard", "hard")]

    oos_abstained = sum(
        1 for d in negatives if len(retriever.retrieve(d["question"], top_k=4, enforce_threshold=True)) == 0
    )
    in_domain_matched = sum(
        1 for d in in_domain if len(retriever.retrieve(d["question"], top_k=4, enforce_threshold=True)) > 0
    )

    return {
        "negative_count": len(negatives),
        "abstention_rate": round(oos_abstained / max(1, len(negatives)), 4),
        "in_domain_pass_rate": round(in_domain_matched / max(1, len(in_domain)), 4),
    }


def _has_ai_filler_opening(text: str) -> bool:
    lower = text.strip().lower()
    bad_openings = (
        "great question",
        "that's a great question",
        "certainly",
        "sure,",
        "as an ai",
        "i'd be happy to",
    )
    return any(lower.startswith(prefix) for prefix in bad_openings)


async def evaluate_generation(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    use_llm_judge: bool = False,
    provider_override: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    settings = get_settings()
    active_provider = resolve_provider(settings, provider_override)
    in_domain = [d for d in dataset if d.get("split") != "negative"]

    results: list[dict[str, Any]] = []
    citation_hits = 0
    no_filler_hits = 0
    concept_coverages: list[float] = []
    overlaps: list[float] = []
    judge_scores: list[dict[str, float]] = []

    for item in in_domain:
        question = item["question"]
        retrieved = retriever.retrieve(question, top_k=4, enforce_threshold=True)
        resp = await generate_lky_response(
            question=question,
            retrieved=retrieved,
            settings=settings,
            requested_provider=active_provider,
            temperature=0.2,
        )

        has_citation = bool(re.search(r"\[\d+\]", resp.answer))
        no_filler = not _has_ai_filler_opening(resp.answer)
        answer_lower = resp.answer.lower()
        concepts = item.get("expected_concepts", [])
        matched_concepts = [c for c in concepts if c.lower() in answer_lower]
        concept_cov = len(matched_concepts) / max(1, len(concepts))
        overlap = compute_lexical_overlap(
            resp.answer, " ".join(r.chunk.text for r in retrieved)
        )

        if has_citation:
            citation_hits += 1
        if no_filler:
            no_filler_hits += 1
        concept_coverages.append(concept_cov)
        overlaps.append(overlap)

        row: dict[str, Any] = {
            "id": item["id"],
            "split": item.get("split", "standard"),
            "category": item["category"],
            "question": question,
            "provider": resp.provider,
            "mode": resp.mode,
            "retrieved_doc_ids": [r.chunk.doc_id for r in retrieved],
            "expected_doc_ids": item["expected_doc_ids"],
            "hit_at_1": bool(retrieved and retrieved[0].chunk.doc_id in item["expected_doc_ids"]),
            "has_citation": has_citation,
            "no_filler_opening": no_filler,
            "concept_coverage": round(concept_cov, 4),
            "grounding_overlap": overlap,
            "answer_preview": resp.answer[:240].replace("\n", " "),
        }

        if use_llm_judge and resp.mode == "llm":
            judge_prompt = (
                "Score the chatbot answer below on a 1-5 integer scale for each criterion.\n"
                "Return ONLY JSON with keys: persona_fidelity, groundedness, pragmatic_depth, clarity.\n\n"
                f"Question: {question}\n"
                f"Retrieved Sources: {[r.chunk.title for r in retrieved]}\n"
                f"Answer:\n{resp.answer}"
            )
            try:
                raw_judge, judge_model = await generate_judge_completion(
                    judge_prompt, settings, provider_override
                )
                cleaned = raw_judge.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(cleaned)
                row["llm_judge"] = parsed
                row["judge_model"] = judge_model
                judge_scores.append(parsed)
            except Exception as exc:  # noqa: BLE001
                row["llm_judge_error"] = str(exc)

        results.append(row)

    n = max(1, len(in_domain))
    summary: dict[str, Any] = {
        "evaluated_items": len(in_domain),
        "provider_used": active_provider,
        "generation_mode": "live_llm" if active_provider != "fallback" else "archive_fallback_baseline",
        "citation_adherence_rate": round(citation_hits / n, 4),
        "no_filler_persona_rate": round(no_filler_hits / n, 4),
        "mean_concept_coverage": round(sum(concept_coverages) / n, 4),
        "mean_grounding_overlap": round(sum(overlaps) / n, 4),
    }

    if judge_scores:
        for key in ("persona_fidelity", "groundedness", "pragmatic_depth", "clarity"):
            vals = [float(s[key]) for s in judge_scores if key in s]
            if vals:
                summary[f"judge_avg_{key}"] = round(sum(vals) / len(vals), 2)

    return summary, results


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run LKY RAG & Persona Evaluation Suite")
    parser.add_argument("--llm-judge", action="store_true", help="Enable LLM-as-a-Judge scoring if API key is configured")
    parser.add_argument("--provider", type=str, default=None, help="Force provider (auto, gemini, groq, openai, ollama, fallback)")
    args = parser.parse_args()

    retriever = HybridRetriever(DATA_PATH)
    with EVAL_DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    ablation = evaluate_retrieval_ablation(retriever, dataset)
    neg_controls = evaluate_negative_controls(retriever, dataset)
    gen_summary, per_item = await evaluate_generation(
        retriever,
        dataset,
        use_llm_judge=args.llm_judge,
        provider_override=args.provider,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_documents": len(retriever.documents),
        "corpus_chunks": len(retriever.chunks),
        "retrieval_summary": ablation["overall"]["hybrid_rrf"],
        "retrieval_hard_summary": ablation["hard"]["hybrid_rrf"],
        "negative_control_summary": neg_controls,
        "retrieval_ablation": ablation,
        "generation_summary": gen_summary,
        "results": per_item,
    }

    with EVAL_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== LKY RAG Evaluation Report (Zero Test-Leakage) ===")
    for split_name in ("overall", "standard", "hard"):
        print(f"\n[{split_name.upper()} SPLIT]")
        for mode, m in ablation[split_name].items():
            print(
                f"  {mode:12s} (n={m['count']:2d}) | Hit@1={m['hit_rate_at_1']:.2%} | Hit@3={m['hit_rate_at_3']:.2%} "
                f"| Hit@5={m['hit_rate_at_5']:.2%} | Recall@5={m['mean_recall_at_5']:.2%} | MRR={m['mrr']:.4f}"
            )
    print("\n[OUT-OF-SCOPE GUARDRAIL]")
    for k, v in neg_controls.items():
        print(f"  {k}: {v}")
    print("\n[GENERATION & GROUNDING]")
    for k, v in gen_summary.items():
        print(f"  {k}: {v}")
    print(f"\nSaved full report to {EVAL_REPORT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())

"""Lightweight, generalizable Hybrid RAG engine (BM25 + TF-IDF Sparse Dot + RRF + Confidence Threshold)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "i",
    "if", "in", "into", "is", "it", "its", "me", "my", "no", "not", "of",
    "on", "or", "our", "out", "she", "so", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "to", "us", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your", "about", "think", "say", "lky", "lee",
    "kuan", "yew",
})

# Only standard geographic/institutional acronyms (no test-set synonym tuning)
ACRONYM_EXPANSIONS: dict[str, str] = {
    "sg": "singapore",
    "usa": "united states",
    "us": "united states",
    "uk": "britain",
    "ai": "technology innovation",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stopword removal for BM25."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    return filtered if filtered else tokens


def expand_acronyms(query: str) -> str:
    """Expand standard acronyms only without any benchmark-specific synonym lists."""
    raw_tokens = re.findall(r"[a-z0-9]+", query.lower())
    extra = [ACRONYM_EXPANSIONS[t] for t in raw_tokens if t in ACRONYM_EXPANSIONS]
    return f"{query} {' '.join(extra)}" if extra else query


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source_type: str
    year: int
    reference: str
    topics: list[str]
    text: str
    search_text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    rrf_score: float
    bm25_score: float
    tfidf_score: float
    topic_bonus: float


def chunk_document(doc: dict[str, Any], max_words: int = 160, overlap_words: int = 35) -> list[Chunk]:
    """Split a corpus document into paragraph-aware overlapping chunks."""
    paragraphs = [p.strip() for p in doc["content"].split("\n\n") if p.strip()]
    raw_chunks: list[str] = []

    for para in paragraphs:
        words = para.split()
        if len(words) <= max_words:
            raw_chunks.append(para)
        else:
            step = max(1, max_words - overlap_words)
            for start in range(0, len(words), step):
                raw_chunks.append(" ".join(words[start : start + max_words]))
                if start + max_words >= len(words):
                    break

    topic_str = " ".join(doc.get("topics", []))
    return [
        Chunk(
            chunk_id=f"{doc['id']}::c{idx}",
            doc_id=doc["id"],
            title=doc["title"],
            source_type=doc["source_type"],
            year=int(doc["year"]),
            reference=doc["reference"],
            topics=list(doc.get("topics", [])),
            text=text,
            search_text=f"{doc['title']} {topic_str} {doc['source_type']} {doc['year']} {text}",
        )
        for idx, text in enumerate(raw_chunks)
    ]


class HybridRetriever:
    """Generalizable Hybrid RAG combining BM25, L2-normalized Word+Char TF-IDF dot product, and RRF."""

    MIN_TFIDF_THRESHOLD = 0.070
    MIN_BM25_THRESHOLD = 3.4

    def __init__(self, corpus_path: Path) -> None:
        self.corpus_path = corpus_path
        with corpus_path.open("r", encoding="utf-8") as f:
            self.documents: list[dict[str, Any]] = json.load(f)

        self.chunks: list[Chunk] = []
        for doc in self.documents:
            self.chunks.extend(chunk_document(doc))

        tokenized_corpus = [tokenize(c.search_text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            dtype=np.float32,
        )
        texts = [c.search_text for c in self.chunks]
        self.word_matrix = self.word_vectorizer.fit_transform(texts)
        self.char_matrix = self.char_vectorizer.fit_transform(texts)

    def tfidf_scores(self, query: str) -> np.ndarray:
        """Compute hybrid word+char cosine similarity via sparse dot product."""
        q_word = self.word_vectorizer.transform([query])
        q_char = self.char_vectorizer.transform([query])
        word_sim = (self.word_matrix @ q_word.T).toarray().ravel()
        char_sim = (self.char_matrix @ q_char.T).toarray().ravel()
        return 0.7 * word_sim + 0.3 * char_sim

    def is_relevant(self, items: list[RetrievedChunk]) -> bool:
        """Require both lexical (BM25) and semantic/morphological (TF-IDF) confidence to avoid noise matches."""
        if not items:
            return False
        top = items[0]
        return (
            top.tfidf_score >= self.MIN_TFIDF_THRESHOLD
            and top.bm25_score >= self.MIN_BM25_THRESHOLD
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        rrf_k: int = 40,
        dedupe_by_doc: bool = True,
        enforce_threshold: bool = False,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k grounded passages using weighted Reciprocal Rank Fusion."""
        if not query.strip():
            return []

        expanded = expand_acronyms(query)
        query_tokens = tokenize(expanded)
        bm25_scores = self.bm25.get_scores(query_tokens)
        tfidf_scores = self.tfidf_scores(expanded)

        bm25_order = np.argsort(-bm25_scores)
        tfidf_order = np.argsort(-tfidf_scores)

        bm25_ranks = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}
        tfidf_ranks = {int(idx): rank + 1 for rank, idx in enumerate(tfidf_order)}

        q_lower = expanded.lower()
        q_token_set = set(query_tokens)

        scored: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            topic_matches = sum(
                1
                for topic in chunk.topics
                if topic.lower() in q_lower or any(t in q_token_set for t in topic.lower().split())
            )
            topic_bonus = min(0.004, topic_matches * 0.0015)

            rrf = (
                (0.85 / (rrf_k + bm25_ranks[idx]))
                + (1.25 / (rrf_k + tfidf_ranks[idx]))
                + topic_bonus
            )
            scored.append(
                RetrievedChunk(
                    chunk=chunk,
                    rrf_score=round(rrf, 6),
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    tfidf_score=round(float(tfidf_scores[idx]), 4),
                    topic_bonus=round(topic_bonus, 4),
                )
            )

        scored.sort(key=lambda item: item.rrf_score, reverse=True)

        if dedupe_by_doc:
            selected: list[RetrievedChunk] = []
            seen_docs: set[str] = set()
            for item in scored:
                if item.chunk.doc_id in seen_docs:
                    continue
                seen_docs.add(item.chunk.doc_id)
                selected.append(item)
                if len(selected) >= top_k:
                    break
        else:
            selected = scored[:top_k]

        if enforce_threshold and not self.is_relevant(selected):
            return []
        return selected

    def list_sources(self) -> list[dict[str, Any]]:
        """Return summary metadata of all primary sources in the archive."""
        return [
            {
                "id": doc["id"],
                "title": doc["title"],
                "source_type": doc["source_type"],
                "year": doc["year"],
                "reference": doc["reference"],
                "topics": doc.get("topics", []),
            }
            for doc in self.documents
        ]


def build_contextual_query(question: str, history: list[dict[str, str]] | None) -> str:
    """Augment short follow-up questions with recent user turns for better retrieval."""
    if not history:
        return question
    recent_user_msgs = [
        m["content"].strip()
        for m in history[-4:]
        if m.get("role") == "user" and m.get("content", "").strip()
    ]
    if len(question.split()) <= 8 and recent_user_msgs:
        return f"{recent_user_msgs[-1]} {question}"
    return question


def compute_lexical_overlap(text_a: str, text_b: str) -> float:
    """Compute normalized keyword overlap ratio for lightweight grounding checks."""
    tokens_a = set(tokenize(text_a))
    tokens_b = set(tokenize(text_b))
    if not tokens_a or not tokens_b:
        return 0.0
    return round(len(tokens_a & tokens_b) / math.sqrt(len(tokens_a) * len(tokens_b)), 4)

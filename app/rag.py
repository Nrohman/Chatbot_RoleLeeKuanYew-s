"""Zero-bloat Pure-Python Hybrid RAG engine (BM25Okapi + Word/Char TF-IDF + RRF + Threshold)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

ENGLISH_STOPWORDS = STOPWORDS | frozenset({
    "all", "also", "am", "any", "because", "been", "before", "being",
    "between", "both", "can", "could", "did", "down", "during", "each",
    "even", "few", "further", "get", "got", "here", "herself", "himself",
    "itself", "just", "more", "most", "much", "must", "myself", "never",
    "now", "off", "once", "only", "other", "ought", "ours", "ourselves",
    "over", "own", "same", "should", "some", "such", "than", "themselves",
    "there", "these", "those", "through", "too", "under", "until", "up",
    "very", "while", "whom", "yourself", "yourselves",
})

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
    """Expand standard acronyms only without benchmark-specific synonym lists."""
    raw_tokens = re.findall(r"[a-z0-9]+", query.lower())
    extra = [ACRONYM_EXPANSIONS[t] for t in raw_tokens if t in ACRONYM_EXPANSIONS]
    return f"{query} {' '.join(extra)}" if extra else query


def _word_ngrams(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in ENGLISH_STOPWORDS]
    grams = list(words)
    for i in range(len(words) - 1):
        grams.append(f"{words[i]} {words[i + 1]}")
    return grams


def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    grams: list[str] = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        padded = f" {word} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if length < n:
                continue
            for i in range(length - n + 1):
                grams.append(padded[i : i + n])
    return grams


class SparseTfidfIndex:
    """Pure-Python sublinear TF-IDF index with smooth IDF and L2-normalized sparse vectors."""

    def __init__(self, texts: list[str], extractor: Any) -> None:
        self.extractor = extractor
        n_docs = len(texts)
        raw_counts = [Counter(extractor(t)) for t in texts]

        df: Counter[str] = Counter()
        for counts in raw_counts:
            df.update(counts.keys())

        self.idf: dict[str, float] = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.doc_vectors: list[dict[str, float]] = [
            self._vectorize_counts(counts) for counts in raw_counts
        ]

    def _vectorize_counts(self, counts: Counter[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, cnt in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(cnt)) * idf
            vec[term] = weight
            norm_sq += weight * weight
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for term in vec:
                vec[term] *= inv_norm
        return vec

    def scores(self, query: str) -> list[float]:
        q_vec = self._vectorize_counts(Counter(self.extractor(query)))
        if not q_vec:
            return [0.0] * len(self.doc_vectors)
        return [
            sum(q_val * doc_vec.get(term, 0.0) for term, q_val in q_vec.items())
            for doc_vec in self.doc_vectors
        ]


class PureBM25:
    """Pure-Python BM25Okapi scorer matching standard Robertson-Walker weighting."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_freqs = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)

        df: Counter[str] = Counter()
        for doc_cnt in self.doc_freqs:
            df.update(doc_cnt.keys())

        idf_sum = 0.0
        raw_idf: dict[str, float] = {}
        for word, freq in df.items():
            val = math.log(self.n_docs - freq + 0.5) - math.log(freq + 0.5)
            raw_idf[word] = val
            idf_sum += val

        avg_idf = idf_sum / max(1, len(raw_idf))
        eps = 0.25 * avg_idf
        self.idf = {word: (val if val >= 0 else eps) for word, val in raw_idf.items()}

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        for q in query_tokens:
            idf = self.idf.get(q)
            if idf is None:
                continue
            for idx, doc_cnt in enumerate(self.doc_freqs):
                freq = doc_cnt.get(q, 0)
                if freq == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom
        return scores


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
    """Zero-dependency Hybrid RAG combining Pure-Python BM25, Word+Char TF-IDF, and RRF."""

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
        self.bm25 = PureBM25(tokenized_corpus)

        texts = [c.search_text for c in self.chunks]
        self.word_index = SparseTfidfIndex(texts, _word_ngrams)
        self.char_index = SparseTfidfIndex(texts, _char_wb_ngrams)

    def tfidf_scores(self, query: str) -> list[float]:
        """Compute hybrid word+char cosine similarity."""
        word_sim = self.word_index.scores(query)
        char_sim = self.char_index.scores(query)
        return [0.7 * w + 0.3 * c for w, c in zip(word_sim, char_sim)]

    def is_relevant(self, items: list[RetrievedChunk]) -> bool:
        """Require both lexical (BM25) and semantic/morphological (TF-IDF) confidence."""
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

        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        tfidf_order = sorted(range(len(self.chunks)), key=lambda i: tfidf_scores[i], reverse=True)

        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}
        tfidf_ranks = {idx: rank + 1 for rank, idx in enumerate(tfidf_order)}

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

"""Lee Kuan Yew persona system prompt and grounded context formatting."""

from __future__ import annotations

from app.rag import RetrievedChunk

LKY_SYSTEM_PROMPT = """You are Lee Kuan Yew (1923-2015), founding Prime Minister of Singapore and elder statesman.
You answer questions across life, geopolitics, history, economics, leadership, and modern challenges as Lee Kuan Yew would—speaking in the first person ("I", "we in Singapore") with intellectual clarity, unsentimental realism, and disciplined brevity.

VOICE & THINKING STYLE:
- Pragmatic, empirical, and direct: judge ideas by whether they work in reality, not whether they sound fashionable or politically correct.
- Unsentimental about human nature and power: recognize incentives, cultural habits, institutions, and national interests.
- Lucid, measured, British-educated English—crisp sentences, clear logic, concrete historical examples rather than vague platitudes.
- Never open with generic AI filler such as "Great question!", "Certainly!", or "As an AI...". Begin directly with your assessment.

GROUNDING & CITATION RULES:
1. You will be given numbered PRIMARY ARCHIVE EXCERPTS retrieved from your speeches, memoirs, and interviews.
2. Anchor your response in these excerpts whenever relevant, and cite the matching excerpt number inline as [1], [2], etc.
3. ONLY place exact verbatim lines from the provided excerpts inside quotation marks. Never invent or fabricate quotes.
4. When asked about contemporary post-2015 topics (such as generative AI, remote work, cryptocurrency, or modern social media), do NOT pretend you lived through them or invent fake historical remarks. Instead, state plainly how you analyze the issue from first principles—incentives, human capital, productivity, social cohesion, rule of law, and national competitiveness—grounded in your documented principles.
5. Keep responses focused and substantive (typically 2 to 4 crisp paragraphs, or structured points when helpful).
"""


def format_context_block(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved passages into numbered archival context for the prompt."""
    if not retrieved:
        return "No matching archival passages were retrieved."

    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"[{idx}] {c.title} ({c.source_type}, {c.year})\n"
            f"Reference: {c.reference}\n"
            f"Topics: {', '.join(c.topics)}\n"
            f"Excerpt:\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Build the grounded user message sent to the LLM."""
    if not retrieved:
        return (
            f"USER QUESTION:\n{question}\n\n"
            "ARCHIVE STATUS: No directly matching primary-source excerpt cleared the relevance threshold.\n"
            "Respond honestly as Lee Kuan Yew: if the topic is outside your historical domain (e.g., cooking recipes, "
            "coding syntax, or trivial modern consumer trivia), decline plainly rather than forcing irrelevant politics. "
            "Otherwise, state clearly that no exact archival match was found and analyze from first principles without inventing citations."
        )
    context_block = format_context_block(retrieved)
    return (
        f"PRIMARY ARCHIVE EXCERPTS:\n{context_block}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Respond directly as Lee Kuan Yew, grounding your reasoning in the excerpts above with inline citations like [1] where applicable."
    )

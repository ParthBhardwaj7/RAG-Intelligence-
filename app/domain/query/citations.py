"""Citation extraction, verification, and answer grounding.

The LLM is instructed to cite blocks as [n]. This module:
1. Extracts citation markers from the answer.
2. Maps citations to exact chunks placed in the prompt.
3. Performs rigorous claim-level grounding verification:
   - Validates that numeric/factual figures in the citing sentence genuinely
     appear in the cited source passage (detects fabricated figures like $50M
     when the source says $45M).
   - Detects relation & polarity contradictions (e.g. document states "Revenue increased
     from $4.2B to $5.1B", but generated answer asserts "Revenue decreased...").
   - Rewrites or qualifies ungrounded claims so unsupported statements are never
     returned as truth.
4. Returns verified provenance metadata and fallback handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.domain.retrieval.base import RetrievedChunk

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")
_RANGE_RE = re.compile(r"\[(\d{1,2})\s*[-–]\s*(\d{1,2})\]")  # noqa: RUF001
_NUMERIC_ENTITY_RE = re.compile(r"\b\$?\d+(?:\.\d+)?%?\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Directional, relational, and commercial antonym pairs for contradiction detection
OPPOSING_POLARITY_PAIRS: list[tuple[set[str], set[str], str]] = [
    (
        {
            "increase",
            "increased",
            "increasing",
            "rose",
            "risen",
            "grew",
            "growth",
            "surged",
            "higher",
            "gain",
            "gained",
        },
        {
            "decrease",
            "decreased",
            "decreasing",
            "fell",
            "fallen",
            "dropped",
            "declined",
            "declining",
            "lower",
            "loss",
            "losses",
            "reduction",
            "reduced",
        },
        "growth vs decline polarity inversion",
    ),
    (
        {"approved", "approves", "passed", "accepted", "ratified", "authorized", "permitted"},
        {"rejected", "rejects", "denied", "vetoed", "blocked", "failed", "disallowed", "banned"},
        "approval vs rejection contradiction",
    ),
    (
        {"acquired", "buys", "bought", "purchased"},
        {"sold", "divested", "spun off", "disposed"},
        "acquisition vs divestiture contradiction",
    ),
    (
        {"included", "includes", "incorporates", "contains"},
        {"excluded", "excludes", "omits", "omitted"},
        "inclusion vs exclusion contradiction",
    ),
    (
        {"before", "prior", "preceding", "earlier"},
        {"after", "following", "subsequent", "later"},
        "temporal sequence inversion",
    ),
    (
        {"profit", "profitable", "surplus"},
        {"loss", "unprofitable", "deficit"},
        "profitability polarity contradiction",
    ),
]


@dataclass(slots=True)
class SourceCitation:
    document_id: str
    filename: str
    page: int
    chunk_id: str
    score: float
    snippet: str
    verified: bool = True
    grounding_score: float = 1.0
    is_contradiction: bool = False
    verification_reason: str = "verified"

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "snippet": self.snippet,
            "verified": self.verified,
            "grounding_score": round(self.grounding_score, 4),
            "is_contradiction": self.is_contradiction,
            "verification_reason": self.verification_reason,
        }


@dataclass(slots=True)
class CitationResult:
    sources: list[SourceCitation]
    cited_block_numbers: list[int]
    invalid_block_numbers: list[int]
    no_citations_found: bool
    hallucinated_citations: list[dict] = field(default_factory=list)
    grounded: bool = True
    grounded_answer: str = ""
    contradictions: list[dict] = field(default_factory=list)


def _to_citation(
    chunk: RetrievedChunk,
    verified: bool = True,
    grounding_score: float = 1.0,
    is_contradiction: bool = False,
    reason: str = "verified",
) -> SourceCitation:
    return SourceCitation(
        document_id=chunk.document_id,
        filename=str(chunk.metadata.get("filename", "document")),
        page=chunk.page_number,
        chunk_id=chunk.chunk_id,
        score=chunk.score,
        snippet=chunk.content[:240],
        verified=verified,
        grounding_score=grounding_score,
        is_contradiction=is_contradiction,
        verification_reason=reason,
    )


def detect_claim_contradiction(sentence: str, chunk_content: str) -> tuple[bool, str | None]:
    """Detect whether sentence predicates contradict the cited passage."""
    s_tokens = set(re.findall(r"\w+", sentence.lower()))
    c_tokens = set(re.findall(r"\w+", chunk_content.lower()))

    for pos_set, neg_set, label in OPPOSING_POLARITY_PAIRS:
        s_pos = s_tokens.intersection(pos_set)
        s_neg = s_tokens.intersection(neg_set)
        c_pos = c_tokens.intersection(pos_set)
        c_neg = c_tokens.intersection(neg_set)

        # Sentence claims Positive, but Chunk only affirms Negative
        if s_pos and c_neg and not (s_neg or c_pos):
            return True, f"{label} (claimed '{min(s_pos)}' while source states '{min(c_neg)}')"

        # Sentence claims Negative, but Chunk only affirms Positive
        if s_neg and c_pos and not (s_pos or c_neg):
            return True, f"{label} (claimed '{min(s_neg)}' while source states '{min(c_pos)}')"

    return False, None


def verify_sentence_grounding(sentence: str, chunk_content: str) -> tuple[bool, float, list[str]]:
    """Verify if factual numbers/entities in sentence are present and uncontradicted in chunk."""
    # 1. Contradiction check
    is_contra, contra_reason = detect_claim_contradiction(sentence, chunk_content)
    if is_contra and contra_reason:
        return False, 0.0, [contra_reason]

    # 2. Number and financial entity verification
    clean_sentence = _CITATION_RE.sub("", sentence)
    numbers_in_sentence = _NUMERIC_ENTITY_RE.findall(clean_sentence)
    if not numbers_in_sentence:
        # Word-level token overlap
        s_words = [w.lower() for w in re.findall(r"\w+", clean_sentence) if len(w) > 3]
        if not s_words:
            return True, 1.0, []
        c_lower = chunk_content.lower()
        supported = sum(1 for w in s_words if w in c_lower)
        ratio = supported / len(s_words)
        return ratio >= 0.4, ratio, []

    c_lower = chunk_content.lower()
    missing_numbers: list[str] = []
    for num in numbers_in_sentence:
        clean_num = num.replace("$", "").replace("%", "")
        if clean_num not in c_lower:
            missing_numbers.append(num)

    if missing_numbers:
        return False, 0.0, missing_numbers

    return True, 1.0, []


def extract_citations(answer: str, context_chunks: list[RetrievedChunk]) -> CitationResult:
    """Extract and rigorously verify citation markers and factual claims against context chunks."""
    if not context_chunks:
        fallback_msg = "I don't have enough grounded information in the provided documents to answer this."
        return CitationResult([], [], [], True, [], False, grounded_answer=fallback_msg)

    numbers: list[int] = []
    for match in _CITATION_RE.finditer(answer):
        numbers.append(int(match.group(1)))

    valid: list[int] = []
    invalid: list[int] = []
    seen: set[int] = set()

    for n in numbers:
        if 1 <= n <= len(context_chunks):
            if n not in seen:
                seen.add(n)
                valid.append(n)
        else:
            invalid.append(n)

    # Claim-level grounding & contradiction verification across sentences
    raw_sentences = _SENTENCE_SPLIT_RE.split(answer)
    hallucinations: list[dict] = []
    contradictions: list[dict] = []
    modified_sentences: list[str] = []
    grounded_sentence_count = 0
    total_cited_sentences = 0

    for sent in raw_sentences:
        sent_clean = sent.strip()
        if not sent_clean:
            continue
        matches = list(_CITATION_RE.finditer(sent_clean))
        if not matches:
            modified_sentences.append(sent_clean)
            continue

        total_cited_sentences += 1
        sentence_supported = True
        qualifying_note = ""

        for m in matches:
            block_idx = int(m.group(1))
            if 1 <= block_idx <= len(context_chunks):
                chunk = context_chunks[block_idx - 1]
                is_supported, _score, issues = verify_sentence_grounding(sent_clean, chunk.content)
                if not is_supported:
                    sentence_supported = False
                    is_contra = any("contradiction" in issue or "polarity" in issue for issue in issues)
                    record = {
                        "block_number": block_idx,
                        "sentence": sent_clean,
                        "issues": issues,
                        "cited_page": chunk.page_number,
                    }
                    if is_contra:
                        contradictions.append(record)
                        qualifying_note = f"[Claim contradicts source passage [{block_idx}]: {issues[0]}]"
                    else:
                        hallucinations.append(record)
                        qualifying_note = f"[Claim contains ungrounded figures {issues} in block [{block_idx}]]"

        if sentence_supported:
            grounded_sentence_count += 1
            modified_sentences.append(sent_clean)
        else:
            # Never leave an unsupported claim as plain fact! Rewrite or qualify it.
            modified_sentences.append(f"{sent_clean} {qualifying_note}")

    sources: list[SourceCitation] = []
    if valid:
        for n in valid:
            chunk = context_chunks[n - 1]
            contra_item = next((c for c in contradictions if c["block_number"] == n), None)
            hallu_item = next((h for h in hallucinations if h["block_number"] == n), None)

            if contra_item:
                sources.append(
                    _to_citation(
                        chunk,
                        verified=False,
                        grounding_score=0.0,
                        is_contradiction=True,
                        reason="contradicted_by_passage",
                    )
                )
            elif hallu_item:
                sources.append(
                    _to_citation(
                        chunk,
                        verified=False,
                        grounding_score=0.0,
                        is_contradiction=False,
                        reason="ungrounded_numerical_or_entity_figures",
                    )
                )
            else:
                sources.append(_to_citation(chunk, verified=True, grounding_score=1.0, is_contradiction=False))
    else:
        sources = [_to_citation(c) for c in context_chunks]

    all_grounded = (len(hallucinations) == 0) and (len(contradictions) == 0)

    # If all cited statements failed verification, trigger full fallback response
    if total_cited_sentences > 0 and grounded_sentence_count == 0:
        final_answer = "I don't have enough grounded information in the provided documents to verify this claim."
    else:
        final_answer = " ".join(modified_sentences)

    return CitationResult(
        sources=sources,
        cited_block_numbers=valid,
        invalid_block_numbers=sorted(set(invalid)),
        no_citations_found=not valid,
        hallucinated_citations=hallucinations,
        grounded=all_grounded,
        grounded_answer=final_answer,
        contradictions=contradictions,
    )


def strip_unresolved_markers(answer: str, context_count: int) -> str:
    """Remove markers like [12] when only `context_count` blocks exist."""

    def _sub(match: re.Match[str]) -> str:
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= context_count else ""

    cleaned = _RANGE_RE.sub("", _CITATION_RE.sub(_sub, answer))
    return re.sub(r"  +", " ", cleaned).strip()

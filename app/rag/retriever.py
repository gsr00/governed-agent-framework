"""Local markdown retrieval utilities for policy grounding."""

from dataclasses import dataclass
from pathlib import Path
import re

from app.models.contracts import Citation


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class PolicyChunk:
    """One indexed chunk from a local markdown policy source."""

    citation: Citation
    text: str
    token_set: frozenset[str]


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked retrieval result for policy grounding."""

    citation: Citation
    score: int
    snippet: str


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _extract_title(markdown_text: str, fallback: str) -> str:
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip() or fallback
    return fallback


def _split_chunks(markdown_text: str, max_chars: int = 500) -> list[str]:
    paragraphs = [chunk.strip() for chunk in re.split(r"\n\s*\n", markdown_text) if chunk.strip()]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = paragraph
    if current:
        chunks.append(current)
    return chunks


class LocalPolicyRetriever:
    """Keyword-scored retrieval over local markdown policies."""

    def __init__(self, policy_dir: str | Path = "./data/policies") -> None:
        self._policy_dir = Path(policy_dir)
        self._chunks = self._load_chunks()

    def _load_chunks(self) -> list[PolicyChunk]:
        chunks: list[PolicyChunk] = []
        if not self._policy_dir.exists():
            return chunks

        markdown_files = sorted(self._policy_dir.glob("*.md")) + sorted(self._policy_dir.glob("*.markdown"))
        for file_path in markdown_files:
            source_text = file_path.read_text(encoding="utf-8")
            title = _extract_title(source_text, fallback=file_path.stem.replace("_", " ").title())
            split_chunks = _split_chunks(source_text)
            for index, chunk_text in enumerate(split_chunks, start=1):
                token_set = frozenset(_tokenize(chunk_text))
                if not token_set:
                    continue
                citation = Citation(
                    doc_id=file_path.stem,
                    title=title,
                    version="v1",
                    chunk_id=f"{file_path.stem}-chunk-{index}",
                )
                chunks.append(PolicyChunk(citation=citation, text=chunk_text, token_set=token_set))
        return chunks

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        query_tokens = frozenset(_tokenize(query))
        if not query_tokens or not self._chunks:
            return []

        scored: list[tuple[int, PolicyChunk]] = []
        for chunk in self._chunks:
            overlap = query_tokens.intersection(chunk.token_set)
            if not overlap:
                continue
            scored.append((len(overlap), chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(
                citation=chunk.citation,
                score=score,
                snippet=chunk.text[:220],
            )
            for score, chunk in scored[:top_k]
        ]

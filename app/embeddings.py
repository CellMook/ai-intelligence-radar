"""Embedding client and vector helpers used by semantic event clustering.

Kept separate from the analysis model: embedding models are usually served by a
different runtime (for example Ollama on CPU) than the chat model, so the two
endpoints are configured independently.
"""

from typing import Any

import httpx


def embedding_text(title: str, summary: str = "", content: str = "") -> str:
    """Build the text that represents an article/paper for similarity.

    Title carries most of the signal; the LLM summary adds language-normalised
    context (a Chinese summary still embeds close to an English title).
    """
    parts = [title.strip()[:300]]
    if summary.strip():
        parts.append(summary.strip()[:400])
    elif content.strip():
        parts.append(content.strip()[:300])
    return "\n".join(part for part in parts if part)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def centroid(vectors: list[list[float]]) -> list[float]:
    """Mean vector of a group; empty input yields an empty vector."""
    if not vectors:
        return []
    dim = len(vectors[0])
    if dim == 0 or any(len(vector) != dim for vector in vectors):
        return []
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(dim)]


class EmbeddingClient:
    """Minimal OpenAI-compatible /v1/embeddings client with request batching."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "local",
        timeout: float = 30.0,
        batch_size: int = 16,
    ) -> None:
        if not base_url or not model:
            raise ValueError("embedding base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = max(1, min(64, batch_size))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors, _ = await self.embed_with_usage(texts)
        return vectors

    async def embed_with_usage(self, texts: list[str]) -> tuple[list[list[float]], dict[str, int] | None]:
        """Embed texts in order; also returns summed token usage when the endpoint reports it."""
        vectors: list[list[float]] = []
        prompt_tokens = 0
        for start in range(0, len(texts), self.batch_size):
            batch_vectors, batch_usage = await self._embed_batch(texts[start : start + self.batch_size])
            vectors.extend(batch_vectors)
            prompt_tokens += batch_usage
        usage = {"input": prompt_tokens, "output": 0, "total": prompt_tokens} if prompt_tokens else None
        return vectors, usage

    async def _embed_batch(self, batch: list[str]) -> tuple[list[list[float]], int]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != len(batch):
            raise ValueError(f"embedding endpoint returned {len(data) if isinstance(data, list) else data!r} for {len(batch)} inputs")
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") for item in ordered]
        if any(not isinstance(vector, list) or not vector for vector in vectors):
            raise ValueError("embedding endpoint returned an empty or malformed vector")
        usage = payload.get("usage")
        prompt_tokens = int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
        return [vector for vector in vectors if isinstance(vector, list)], prompt_tokens

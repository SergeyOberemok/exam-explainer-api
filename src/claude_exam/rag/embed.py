"""Text to vectors. The index asks an `Embedder` and never names a provider, like the
pipeline asks an `InterrogationService`; `OllamaEmbedder` is the local one.

Qwen3-Embedding is asymmetric: a query carries a one-line task instruction
(`Instruct: <task>\\nQuery:<text>`, the format of the QwenLM repository), documents are
embedded as they are. Every vector is normalised here, so cosine similarity is a dot
product whatever the server returns after a shortened (`dimensions`) embedding.
"""

import logging
import math
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

# What a search query is for; part of the query text the model sees.
SEARCH_TASK = (
    "Given a question or topic from a Claude certification study vault, retrieve the "
    "question notes and wiki sections that answer or discuss it"
)


class EmbedError(RuntimeError):
    """Embedding failed: the server is down, the model is missing, or the reply is wrong."""


class Embedder(Protocol):
    model: str
    dims: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str, task: str = SEARCH_TASK) -> list[float]: ...


def normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


def query_text(text: str, task: str = SEARCH_TASK) -> str:
    return f"Instruct: {task}\nQuery:{text}"


class OllamaEmbedder:
    """`POST /api/embed` of a local Ollama server, in batches."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dims: int,
        batch: int = 16,
        timeout: float = 600.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.dims = dims
        self.batch = max(1, batch)
        self._url = base_url.rstrip("/") + "/api/embed"
        self._client = client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        body = {
            "model": self.model,
            "input": texts,
            "dimensions": self.dims,
            "truncate": True,
        }
        try:
            response = self._client.post(self._url, json=body)
        except httpx.HTTPError as exc:
            raise EmbedError(
                f"Ollama is not reachable at {self._url} ({exc}). Is `ollama serve` running?"
            ) from exc
        if response.status_code == 404:
            raise EmbedError(
                f"Ollama has no model {self.model!r}: run `ollama pull {self.model}`"
            )
        if response.status_code != 200:
            raise EmbedError(
                f"Ollama answered {response.status_code}: {response.text[:300]}"
            )
        vectors = response.json().get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbedError(
                f"Ollama returned {len(vectors or [])} embeddings for {len(texts)} texts"
            )
        if any(len(v) != self.dims for v in vectors):
            raise EmbedError(
                f"{self.model} returned {len(vectors[0])} dimensions, not {self.dims}; "
                "the model may not support `dimensions`: set EMBED_DIMS to its size"
            )
        return [normalise(v) for v in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch):
            out.extend(self._embed(texts[start : start + self.batch]))
            logger.debug("embedded %d/%d", len(out), len(texts))
        return out

    def embed_query(self, text: str, task: str = SEARCH_TASK) -> list[float]:
        return self._embed([query_text(text, task)])[0]

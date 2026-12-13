"""Small, in-memory retrieval engine; no external calls at import time."""
from dataclasses import dataclass
from threading import RLock
from typing import Protocol
import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceEmbedder:
    def __init__(self, model: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True)


@dataclass(frozen=True)
class Chunk:
    source: str
    position: int
    text: str


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError('Require 0 <= overlap < size')
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(' '.join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def normalized(vectors: np.ndarray) -> np.ndarray:
    a = np.asarray(vectors, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError('Expected finite two-dimensional embeddings')
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Zero-length embedding')
    return np.ascontiguousarray(a / norms)


class Retriever:
    def __init__(self, embedder: Embedder, backend: str = 'faiss', max_chunks: int = 5000):
        if backend not in {'faiss', 'numpy'}:
            raise ValueError('Unknown backend')
        self.embedder, self.backend, self.max_chunks = embedder, backend, max_chunks
        self.chunks: list[Chunk] = []
        self.vectors = None
        self.index = None
        self.lock = RLock()

    def ingest(self, source: str, text: str) -> int:
        parts = chunk_text(text)
        if not parts:
            raise ValueError('Document is empty')
        with self.lock:
            if len(self.chunks) + len(parts) > self.max_chunks:
                raise ValueError('Index capacity exceeded')
            if any(c.source == source for c in self.chunks):
                raise ValueError('Source already exists')
            vectors = normalized(self.embedder.encode(parts))
            if len(vectors) != len(parts):
                raise ValueError('Embedding count mismatch')
            combined = vectors if self.vectors is None else np.vstack([self.vectors, vectors])
            index = None
            if self.backend == 'faiss':
                import faiss
                index = faiss.IndexFlatIP(combined.shape[1])
                index.add(combined)
            self.vectors, self.index = combined, index
            self.chunks.extend(Chunk(source, i, part) for i, part in enumerate(parts))
            return len(parts)

    def search(self, query: str, k: int = 3) -> list[dict]:
        if not query.strip() or k < 1:
            raise ValueError('Query must be nonempty and k positive')
        with self.lock:
            if not self.chunks:
                return []
            q = normalized(self.embedder.encode([query]))
            k = min(k, len(self.chunks))
            if self.backend == 'faiss':
                scores, ids = self.index.search(q, k)
                pairs = zip(ids[0], scores[0])
            else:
                scores = self.vectors @ q[0]
                pairs = [(i, scores[i]) for i in np.argsort(-scores, kind='stable')[:k]]
            return [dict(source=self.chunks[i].source, position=self.chunks[i].position,
                         text=self.chunks[i].text, score=float(score)) for i, score in pairs]

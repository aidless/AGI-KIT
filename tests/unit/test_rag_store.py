"""RagStore contract: chunk bounds, single-write bulk ingest, search round-trip."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agi_kit.rag.store import RagStore

pytest.importorskip("faiss")


class _HashEmbedder:
    """Deterministic stand-in for SentenceTransformer (no model download)."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):  # noqa: ANN001
        rng = np.random.default_rng(len(texts))
        vecs = rng.normal(size=(len(texts), self.dim)).astype("float32")
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def _store(tmp_path: Path) -> RagStore:
    store = RagStore(index_path=tmp_path / "idx.index", chunk_size=40, chunk_overlap=10)
    store._embedder = _HashEmbedder()
    store._dim = 32
    return store


def test_overlapping_chunks_cannot_stall_the_splitter(tmp_path):
    with pytest.raises(ValueError):
        RagStore(index_path=tmp_path / "i.index", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        RagStore(index_path=tmp_path / "i.index", chunk_size=10, chunk_overlap=11)


def test_bulk_ingest_writes_index_once_and_stays_searchable(tmp_path):
    store = _store(tmp_path)
    saves = {"n": 0}
    original = RagStore._save

    def counting_save():
        saves["n"] += 1
        original(store)

    store._save = counting_save
    added = store.add_texts(["alpha beta gamma", "gamma delta epsilon"], source="bulk")

    assert added == 2
    assert saves["n"] == 1, "bulk path must persist once, not once per document"
    assert (tmp_path / "idx.index").exists()
    hits = store.search("alpha", top_k=2)
    assert len(hits) == 2
    assert all(0.0 <= hit["score"] <= 1.0 + 1e-6 for hit in hits)


def test_add_text_still_persists_each_document(tmp_path):
    store = _store(tmp_path)
    store.add_text("hello world", source="one")
    reloaded = RagStore(index_path=tmp_path / "idx.index", chunk_size=40, chunk_overlap=10)
    assert reloaded.index.ntotal == 1
    assert reloaded._docs[0]["source"] == "one"

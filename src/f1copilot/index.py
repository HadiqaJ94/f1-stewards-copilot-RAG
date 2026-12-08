"""Task R1: embed the chunks once (offline, paid once) and build FAISS + BM25 indexes.

One index per (variant, source), so a search over regulations never pays for decisions.
Embeddings are cached by chunk text hash in data/index/embeddings_cache.npz, so rebuilding
after a small change only embeds the chunks that changed.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from f1copilot import config, llm
from f1copilot.chunk import Chunk

CACHE = config.INDEX / "embeddings_cache.npz"
SOURCES = ("regulations", "decisions")
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the this to was were will
with which who what when where how did does do not no any all been their there than then""".split())


def tokenize(text: str) -> List[str]:
    """BM25 tokens. Keeps article numbers ('b1.8.6', '12.2.1') and paragraph letters ('2d'),
    so exact rule references match; '2(d)' and '2 d)' both become '2d'."""
    t = text.lower()
    t = re.sub(r"\b(\d{1,2})\s*\(?\s*([a-z])\s*\)", r"\1\2", t)
    tokens = re.findall(r"[a-z]?\d+(?:\.\d+)+[a-z]?|[a-z]+\d*[a-z]?|\d+[a-z]?", t)
    return [tok for tok in tokens if tok not in STOPWORDS]


def load_chunks(variant: str) -> List[Chunk]:
    path = config.PROCESSED / f"chunks_{variant}.jsonl"
    return [Chunk.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _key(text: str) -> str:
    return hashlib.sha1(f"{config.EMBED_MODEL}\n{text}".encode()).hexdigest()


def _load_cache() -> Dict[str, np.ndarray]:
    if not CACHE.exists():
        return {}
    data = np.load(CACHE)
    return {k: data["vectors"][i] for i, k in enumerate(data["keys"])}


def _save_cache(cache: Dict[str, np.ndarray]) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    keys = list(cache)
    np.savez_compressed(CACHE, keys=np.array(keys), vectors=np.stack([cache[k] for k in keys]).astype("float32"))


def embed_texts(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Batched, metered, cached, L2-normalised (so inner product == cosine)."""
    cache = _load_cache()
    todo = [t for t in dict.fromkeys(texts) if _key(t) not in cache]
    i = 0
    while i < len(todo):
        batch = todo[i:i + batch_size]
        try:
            vectors = llm.embed(batch)
        except RuntimeError as e:
            if batch_size > 1 and ("413" in str(e) or "too large" in str(e).lower() or "400" in str(e)):
                batch_size = max(1, batch_size // 2)   # request too big: halve the batch
                continue
            raise
        for t, v in zip(batch, vectors):
            cache[_key(t)] = np.asarray(v, dtype="float32")
        i += len(batch)
        if i % 160 < len(batch) or i == len(todo):
            print(f"    embedded {i}/{len(todo)} new texts")
            _save_cache(cache)
    if todo:
        _save_cache(cache)
    matrix = np.stack([cache[_key(t)] for t in texts]).astype("float32")
    faiss.normalize_L2(matrix)
    return matrix


def index_paths(variant: str, source: str) -> Tuple[Path, Path, Path]:
    base = config.INDEX / f"{variant}_{source}"
    return base.with_suffix(".faiss"), base.with_suffix(".ids.json"), base.with_suffix(".bm25.pkl")


def build(variant: str) -> Dict[str, int]:
    chunks = load_chunks(variant)
    counts = {}
    for source in SOURCES:
        part = [c for c in chunks if c.source == source]
        matrix = embed_texts([c.text for c in part])
        assert matrix.shape[1] == config.EMBED_DIM, matrix.shape
        index = faiss.IndexFlatIP(config.EMBED_DIM)   # exact search: under 2,000 vectors
        index.add(matrix)
        faiss_path, ids_path, bm25_path = index_paths(variant, source)
        faiss_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(faiss_path))
        ids_path.write_text(json.dumps([c.chunk_id for c in part]), encoding="utf-8")
        with bm25_path.open("wb") as f:
            pickle.dump(BM25Okapi([tokenize(c.text) for c in part]), f)
        assert index.ntotal == len(part)
        counts[source] = index.ntotal
    return counts

"""Lazily-loaded embedding models with a persistent SQLite embedding cache."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np

from scholarlens.config import Settings, get_settings
from scholarlens.utils import get_logger, l2_normalize, pick_device, sha256_bytes

log = get_logger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingCache:
    """vector cache keyed by sha256(model | content)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, dim INT, vec BLOB)")
        self.lock = threading.Lock()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            batch = keys[i : i + 500]
            q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(batch))})"
            for k, v in self.db.execute(q, batch):
                out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?,?,?)",
                [(k, len(v), np.asarray(v, np.float32).tobytes()) for k, v in items.items()],
            )
            self.db.commit()


class TextEncoder:
    def __init__(self, s: Settings) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = s.models.text_embedding
        self.batch = s.ingest.embed_batch_size
        self.model = SentenceTransformer(self.name, device=pick_device(s.models.device))
        self.cache = EmbeddingCache(s.p.cache_dir / "embeddings.sqlite")
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        keys = [sha256_bytes(f"{self.name}|doc|{t}".encode()) for t in texts]
        cached = self.cache.get_many(keys)
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            vecs = self.model.encode(
                [texts[i] for i in missing],
                batch_size=self.batch,
                normalize_embeddings=True,
                show_progress_bar=len(missing) > 200,
                convert_to_numpy=True,
            )
            new = {keys[i]: v for i, v in zip(missing, vecs, strict=True)}
            self.cache.put_many(new)
            cached.update(new)
        return (
            np.stack([cached[k] for k in keys]).astype(np.float32)
            if keys
            else np.zeros((0, self.dim), np.float32)
        )

    def encode_query(self, query: str) -> np.ndarray:
        v = self.model.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(v, dtype=np.float32)


class ImageEncoder:
    """SigLIP image/text tower for cross-modal (text -> figure image) retrieval."""

    def __init__(self, s: Settings) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.name = s.models.image_embedding
        self.device = pick_device(s.models.device)
        self.model = AutoModel.from_pretrained(self.name).to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(self.name)
        self.cache = EmbeddingCache(s.p.cache_dir / "embeddings.sqlite")

    def _feat(self, out: object) -> np.ndarray:
        t = out if self.torch.is_tensor(out) else out.pooler_output  # type: ignore[attr-defined]
        return l2_normalize(t.float().cpu().numpy())

    def encode_images(self, paths: list[Path], batch: int = 16) -> np.ndarray:
        from PIL import Image

        keys = [sha256_bytes(f"{self.name}|img|".encode() + p.read_bytes()) for p in paths]
        cached = self.cache.get_many(keys)
        missing = [i for i, k in enumerate(keys) if k not in cached]
        new: dict[str, np.ndarray] = {}
        with self.torch.no_grad():
            for i in range(0, len(missing), batch):
                idx = missing[i : i + batch]
                ims = [Image.open(paths[j]).convert("RGB") for j in idx]
                inputs = self.proc(images=ims, return_tensors="pt").to(self.device)
                feats = self._feat(self.model.get_image_features(**inputs))
                new.update({keys[j]: f for j, f in zip(idx, feats, strict=True)})
        if new:
            self.cache.put_many(new)
            cached.update(new)
        dim = 768
        return (
            np.stack([cached[k] for k in keys]).astype(np.float32) if keys else np.zeros((0, dim), np.float32)
        )

    def encode_text(self, query: str) -> np.ndarray:
        with self.torch.no_grad():
            inputs = self.proc(text=[query], padding="max_length", truncation=True, return_tensors="pt").to(
                self.device
            )
            return self._feat(self.model.get_text_features(**inputs))


class Reranker:
    def __init__(self, s: Settings) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(s.models.reranker, device=pick_device(s.models.device), max_length=512)

    def score(self, query: str, docs: list[str], batch: int = 16) -> np.ndarray:
        if not docs:
            return np.zeros(0, np.float32)
        import torch

        # raw logits: the default sigmoid saturates (~0.99) for most on-topic passages
        scores = self.model.predict(
            [(query, d) for d in docs], batch_size=batch, activation_fn=torch.nn.Identity()
        )
        return np.asarray(scores, dtype=np.float32)


_lock = threading.Lock()
_models: dict[str, object] = {}


def _get(kind: str, name: str, factory):  # type: ignore[no-untyped-def]
    with _lock:
        key = f"{kind}:{name}"
        if key not in _models:
            log.info("loading %s model %s", kind, name)
            _models[key] = factory()
        return _models[key]


def get_text_encoder(s: Settings | None = None) -> TextEncoder:
    s = s or get_settings()
    return _get("text", s.models.text_embedding, lambda: TextEncoder(s))  # type: ignore[no-any-return]


def get_image_encoder(s: Settings | None = None) -> ImageEncoder:
    s = s or get_settings()
    return _get("image", s.models.image_embedding, lambda: ImageEncoder(s))  # type: ignore[no-any-return]


def get_reranker(s: Settings | None = None) -> Reranker:
    s = s or get_settings()
    return _get("rerank", s.models.reranker, lambda: Reranker(s))  # type: ignore[no-any-return]

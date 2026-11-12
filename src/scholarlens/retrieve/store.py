"""On-disk index store: SQLite metadata + FAISS dense indices + bm25s sparse indices.

Layout of ``<index_dir>/<name>/``::

    units.sqlite                 all units (text/figure/table) as JSON rows
    dense_<modality>.npy         bge text embeddings of unit text (one per modality)
    dense_figure_image.npy       SigLIP image embeddings of figure crops
    ids_<modality>.json          row -> unit id for each FAISS / BM25 index
    bm25_<modality>/             bm25s index
    manifest.json                models, chunking params, counts, build time
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
import Stemmer

from scholarlens.ingest.schema import Unit

MODALITIES = ("text", "figure", "table")


class VectorIndex:
    """Exact inner-product index (vectors are L2-normalised, so IP == cosine).

    Backends: ``numpy`` (default; brute-force matmul over a memory-mapped .npy file) and
    ``faiss`` (IndexFlatIP). Both return identical rankings. NumPy is the default because the
    faiss-cpu and torch wheels each bundle their own libomp on macOS and the process aborts
    non-deterministically when both are loaded; at ~10k vectors exact search is ~1 ms either way.
    """

    def __init__(self, vecs: np.ndarray, backend: str = "numpy") -> None:
        self.vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        self.backend = backend
        self._faiss: Any = None
        if backend == "faiss":
            import faiss

            self._faiss = faiss.IndexFlatIP(self.vecs.shape[1])
            self._faiss.add(self.vecs)

    def __len__(self) -> int:
        return int(self.vecs.shape[0])

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32)
        k = min(k, len(self))
        if self._faiss is not None:
            scores, rows = self._faiss.search(q, k)
            return scores[0], rows[0]
        with np.errstate(all="ignore"):  # Accelerate BLAS raises spurious FP flags on macOS
            sims = (self.vecs @ q[0]).astype(np.float32)
        if k < len(sims):
            part = np.argpartition(-sims, k - 1)[:k]
            rows = part[np.argsort(-sims[part], kind="stable")]
        else:
            rows = np.argsort(-sims, kind="stable")
        return sims[rows], rows

    def save(self, path: Path) -> None:
        np.save(path, self.vecs)

    @classmethod
    def load(cls, path: Path, backend: str = "numpy") -> VectorIndex:
        return cls(np.load(path, mmap_mode="r" if backend == "numpy" else None), backend)


_stemmer = Stemmer.Stemmer("english")
_TOKEN_CLEAN = re.compile(r"[^\w\s.-]")


def bm25_tokenize(texts: list[str]) -> Any:
    return bm25s.tokenize(
        [_TOKEN_CLEAN.sub(" ", t.lower()) for t in texts],
        stopwords="en",
        stemmer=_stemmer,
        show_progress=False,
    )


def index_text(u: Unit) -> str:
    """The string that is embedded and BM25-indexed for a unit."""
    head = f"{u.title}. {u.section}." if u.section else f"{u.title}."
    return f"{head}\n{u.text}"


@dataclass
class Hit:
    unit: Unit
    score: float
    source: str  # e.g. "bm25:text", "dense:figure", "image:figure", "rrf", "rerank"
    rank: int = 0


class IndexStore:
    def __init__(self, path: Path, vector_backend: str = "numpy") -> None:
        self.path = path
        self.vector_backend = vector_backend
        self._units: dict[str, Unit] | None = None
        self._vec: dict[str, VectorIndex] = {}
        self._bm25: dict[str, bm25s.BM25] = {}
        self._ids: dict[str, list[str]] = {}

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        path: Path,
        units: list[Unit],
        text_vecs: np.ndarray,
        image_vecs: np.ndarray | None,
        manifest: dict[str, Any],
    ) -> IndexStore:
        """Build all indices atomically (write to tmp dir, then swap)."""
        tmp = path.with_name(path.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)

        db = sqlite3.connect(tmp / "units.sqlite")
        db.execute(
            "CREATE TABLE units (id TEXT PRIMARY KEY, paper_id TEXT, modality TEXT, year INT, page INT, figure_id TEXT, json TEXT)"
        )
        db.executemany(
            "INSERT INTO units VALUES (?,?,?,?,?,?,?)",
            [(u.id, u.paper_id, u.modality, u.year, u.page, u.figure_id, u.model_dump_json()) for u in units],
        )
        db.execute("CREATE INDEX idx_paper ON units(paper_id)")
        db.commit()
        db.close()

        counts: dict[str, int] = {}
        for mod in MODALITIES:
            rows = [i for i, u in enumerate(units) if u.modality == mod]
            counts[mod] = len(rows)
            ids = [units[i].id for i in rows]
            (tmp / f"ids_{mod}.json").write_text(json.dumps(ids))
            if not rows:
                continue
            VectorIndex(text_vecs[rows]).save(tmp / f"dense_{mod}.npy")
            bm = bm25s.BM25()
            bm.index(bm25_tokenize([index_text(units[i]) for i in rows]), show_progress=False)
            bm.save(str(tmp / f"bm25_{mod}"))
            if mod == "figure" and image_vecs is not None and len(image_vecs):
                VectorIndex(image_vecs).save(tmp / "dense_figure_image.npy")

        manifest = {**manifest, "counts": counts, "built_at": datetime.now(UTC).isoformat()}
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        if path.exists():
            shutil.rmtree(path)
        tmp.rename(path)
        return cls(path)

    # ------------------------------------------------------------------- read
    def exists(self) -> bool:
        return (self.path / "manifest.json").exists()

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads((self.path / "manifest.json").read_text())  # type: ignore[no-any-return]

    @property
    def units(self) -> dict[str, Unit]:
        if self._units is None:
            db = sqlite3.connect(self.path / "units.sqlite")
            self._units = {
                r[0]: Unit.model_validate_json(r[1]) for r in db.execute("SELECT id, json FROM units")
            }
            db.close()
        return self._units

    def get(self, unit_id: str) -> Unit | None:
        return self.units.get(unit_id)

    def ids(self, modality: str) -> list[str]:
        if modality not in self._ids:
            p = self.path / f"ids_{modality}.json"
            self._ids[modality] = json.loads(p.read_text()) if p.exists() else []
        return self._ids[modality]

    def _vec_index(self, name: str) -> VectorIndex | None:
        if name not in self._vec:
            p = self.path / f"dense_{name}.npy"
            if not p.exists():
                return None
            self._vec[name] = VectorIndex.load(p, self.vector_backend)
        return self._vec[name]

    def _bm25_index(self, modality: str) -> bm25s.BM25 | None:
        if modality not in self._bm25:
            p = self.path / f"bm25_{modality}"
            if not p.exists():
                return None
            self._bm25[modality] = bm25s.BM25.load(str(p))
        return self._bm25[modality]

    def _allowed(
        self, ids: list[str], allow: set[str] | None, k: int, scored: Iterable[tuple[int, float]]
    ) -> list[tuple[str, float]]:
        out = []
        for row, score in scored:
            if row < 0:
                continue
            uid = ids[row]
            if allow is None or uid in allow:
                out.append((uid, float(score)))
                if len(out) >= k:
                    break
        return out

    def dense_search(
        self, modality: str, qvec: np.ndarray, k: int, allow: set[str] | None = None, image: bool = False
    ) -> list[tuple[str, float]]:
        index = self._vec_index(f"{modality}_image" if image else modality)
        ids = self.ids(modality)
        if index is None or not ids:
            return []
        kk = min(len(ids), k if allow is None else max(k * 10, 200))
        scores, rows = index.search(qvec, kk)
        return self._allowed(ids, allow, k, zip(rows.tolist(), scores.tolist(), strict=True))

    def bm25_search(
        self, modality: str, query: str, k: int, allow: set[str] | None = None
    ) -> list[tuple[str, float]]:
        bm = self._bm25_index(modality)
        ids = self.ids(modality)
        if bm is None or not ids:
            return []
        kk = min(len(ids), k if allow is None else max(k * 10, 200))
        tokens = bm25_tokenize([query])
        if not tokens.vocab:
            return []
        rows, scores = bm.retrieve(tokens, k=kk, show_progress=False)
        scored = [(r, s) for r, s in zip(rows[0].tolist(), scores[0].tolist(), strict=True) if s > 0]
        return self._allowed(ids, allow, k, scored)

    def filter_ids(
        self,
        modality: str,
        paper_ids: list[str] | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> set[str] | None:
        if not paper_ids and year_min is None and year_max is None:
            return None
        out = set()
        for uid in self.ids(modality):
            u = self.units[uid]
            if paper_ids and u.paper_id not in paper_ids:
                continue
            if year_min is not None and (u.year or 0) < year_min:
                continue
            if year_max is not None and (u.year or 9999) > year_max:
                continue
            out.add(uid)
        return out

    def papers(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for u in self.units.values():
            p = out.setdefault(
                u.paper_id,
                {
                    "paper_id": u.paper_id,
                    "title": u.title,
                    "year": u.year,
                    "text": 0,
                    "figure": 0,
                    "table": 0,
                },
            )
            p[u.modality] += 1
        return out

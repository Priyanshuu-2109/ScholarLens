"""IndexStore round-trip with synthetic vectors (no ML models needed)."""

import numpy as np

from scholarlens.ingest.schema import Unit
from scholarlens.retrieve.store import IndexStore


def _unit(i: int, modality: str, text: str, paper: str = "p1", year: int = 2020) -> Unit:
    return Unit(
        id=f"{paper}:{modality[0]}{i}",
        paper_id=paper,
        title=f"Paper {paper}",
        year=year,
        modality=modality,
        page=i,
        text=text,
    )  # type: ignore[arg-type]


def _build(tmp_path):
    units = [
        _unit(1, "text", "denoising diffusion probabilistic models generate images"),
        _unit(2, "text", "few-shot segmentation with prototype alignment", paper="p2", year=2019),
        _unit(3, "text", "classifier free guidance trades diversity for fidelity"),
        _unit(1, "figure", "Figure 1: FID versus sampling steps line plot"),
        _unit(1, "table", "Table 1: mIoU on PASCAL-5i per fold", paper="p2", year=2019),
    ]
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(len(units), 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    img = rng.normal(size=(1, 4)).astype(np.float32)
    store = IndexStore.build(tmp_path / "idx", units, vecs, img, {"test": True})
    return store, units, vecs


def test_build_and_reload(tmp_path):
    _build(tmp_path)
    again = IndexStore(tmp_path / "idx")
    assert again.exists()
    assert again.manifest["counts"] == {"text": 3, "figure": 1, "table": 1}
    assert again.get("p1:t1").text.startswith("denoising")  # type: ignore[union-attr]
    assert set(again.papers()) == {"p1", "p2"}


def test_dense_search_exact_match_first(tmp_path):
    store, _, vecs = _build(tmp_path)
    hits = store.dense_search("text", vecs[2], k=3)
    assert hits[0][0] == "p1:t3"
    assert hits[0][1] > 0.99


def test_bm25_search_and_filters(tmp_path):
    store, _, _ = _build(tmp_path)
    hits = store.bm25_search("text", "prototype segmentation", k=3)
    assert hits[0][0] == "p2:t2"
    allow = store.filter_ids("text", paper_ids=["p1"])
    assert allow == {"p1:t1", "p1:t3"}
    assert store.bm25_search("text", "prototype segmentation", k=3, allow=allow) == []
    assert store.filter_ids("text", year_min=2020) == {"p1:t1", "p1:t3"}
    assert store.filter_ids("text") is None


def test_image_index_present(tmp_path):
    store, _, _ = _build(tmp_path)
    hits = store.dense_search("figure", np.ones(4, np.float32), k=5, image=True)
    assert [h[0] for h in hits] == ["p1:f1"]


def test_unknown_query_terms(tmp_path):
    store, _, _ = _build(tmp_path)
    assert store.bm25_search("text", "zzzzqqq", k=3) == []


def test_vector_index_topk_matches_full_sort():
    from scholarlens.retrieve.store import VectorIndex

    rng = np.random.default_rng(1)
    v = rng.normal(size=(500, 16)).astype(np.float32)
    idx = VectorIndex(v)
    q = rng.normal(size=16).astype(np.float32)
    scores, rows = idx.search(q, 10)
    expected = np.argsort(-(v @ q))[:10]
    assert rows.tolist() == expected.tolist()
    assert np.all(np.diff(scores) <= 0)
    assert len(idx.search(q, 10_000)[1]) == 500

"""End-to-end smoke test: ingest 2 generated fixture PDFs, then run hybrid retrieval.

Runs without an LLM server (VLM captions / table summaries are skipped), but downloads
Docling, bge-small, SigLIP and the reranker on first run. Marked ``smoke``.
"""

from pathlib import Path

import pytest

from scholarlens.config import load_settings

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from tests.fixtures.make_fixtures import make_all

    root = tmp_path_factory.mktemp("smoke")
    pdf_dir = root / "pdfs"
    make_all(pdf_dir)
    s = load_settings(
        overrides={
            "paths.data_dir": str(root),
            "paths.pdf_dir": str(pdf_dir),
            "paths.parsed_dir": str(root / "parsed"),
            "paths.index_dir": str(root / "index"),
            "paths.cache_dir": str(root / "cache"),
            "paths.traces_dir": str(root / "traces"),
            "paths.corpus_file": str(root / "none.yaml"),
            "ingest.chunk_size": 80,
            "ingest.chunk_overlap": 10,
            "ingest.min_chunk_words": 5,
        }
    )
    return s


def test_ingest_and_query(env):
    from scholarlens.ingest.pipeline import run_ingest
    from scholarlens.retrieve.retriever import Filters, Retriever

    s = env
    report = run_ingest(s, use_llm=False)
    assert sorted(report.parsed) == ["fixture.0001", "fixture.0002"]
    assert report.units["figure"] == 2 and report.units["table"] == 2 and report.units["text"] >= 4

    # idempotent: a second run re-parses nothing
    report2 = run_ingest(s, use_llm=False)
    assert report2.parsed == [] and sorted(report2.skipped) == ["fixture.0001", "fixture.0002"]

    r = Retriever(s)
    res = r.search("How fast is DDIM compared to DDPM?", top_n=5)
    assert res.hits, "no hits"
    top_papers = [h.unit.paper_id for h in res.hits[:3]]
    assert "fixture.0001" in top_papers

    # table question -> the sampler table should be retrieved
    res = r.search("sampling time in seconds of DDPM DDIM and Ours", modalities=["table"], top_n=3)
    assert res.hits[0].unit.figure_id == "Table 1" and res.hits[0].unit.paper_id == "fixture.0001"
    assert "52.1" in res.hits[0].unit.markdown

    # cross-modal: figure retrieval from a text query
    res = r.search("plot of mean IoU against number of shots", modalities=["figure"], top_n=2)
    assert res.hits[0].unit.paper_id == "fixture.0002" and res.hits[0].unit.figure_id == "Fig.1"
    assert Path(s.p.parsed_dir / res.hits[0].unit.image_path).exists()  # type: ignore[operator]

    # metadata filter
    res = r.search("segmentation prototypes", filters=Filters(paper_ids=["fixture.0001"]), top_n=5)
    assert {h.unit.paper_id for h in res.hits} == {"fixture.0001"}

    # all three retrieval modes run
    for mode in ("dense", "bm25", "hybrid"):
        assert r.search("FID", overrides={"mode": mode, "rerank": False}, top_n=3).hits

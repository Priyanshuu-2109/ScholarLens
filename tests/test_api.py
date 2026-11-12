"""FastAPI endpoint tests with a stubbed agent and a tiny synthetic index (no models)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from scholarlens.ingest.schema import Unit
from scholarlens.retrieve.store import IndexStore


class StubAgent:
    def run(self, question, **kw):
        return {"question": question, "answer": "It is 3.17 [p1, p.1].", "citations": [], "abstained": False}

    def stream(self, question, **kw):
        yield {"type": "route", "route": {"query_type": "factual_text", "modalities": ["text"]}}
        yield {"type": "token", "text": "It is "}
        yield {"type": "token", "text": "3.17"}
        yield {"type": "final", "result": self.run(question)}


class StubRetriever:
    def __init__(self, store):
        self.store = store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from scholarlens import config
    from scholarlens.agent import graph
    from scholarlens.api import app as app_mod
    from scholarlens.retrieve import retriever

    s = config.load_settings(
        overrides={"paths.parsed_dir": str(tmp_path / "parsed"), "paths.index_dir": str(tmp_path / "index")}
    )
    (tmp_path / "parsed" / "p1").mkdir(parents=True)
    Image.new("RGB", (20, 10), "red").save(tmp_path / "parsed" / "p1" / "Fig_1.png")
    units = [
        Unit(id="p1:t1", paper_id="p1", title="T", modality="text", page=1, text="hello"),
        Unit(
            id="p1:fig1",
            paper_id="p1",
            title="T",
            modality="figure",
            page=2,
            figure_id="Fig.1",
            text="a plot",
            image_path="p1/Fig_1.png",
        ),
    ]
    store = IndexStore.build(
        tmp_path / "index" / "main", units, np.eye(2, 4, dtype=np.float32), np.ones((1, 4), np.float32), {}
    )
    monkeypatch.setattr(config, "get_settings", lambda: s)
    monkeypatch.setattr(app_mod, "get_settings", lambda: s)
    monkeypatch.setattr(retriever, "get_retriever", lambda *a, **k: StubRetriever(store))
    monkeypatch.setattr(graph, "get_agent", lambda *a, **k: StubAgent())
    monkeypatch.setattr(app_mod, "_warm", lambda: None)
    with TestClient(app_mod.app) as c:
        yield c


def test_ask_json(client):
    r = client.post("/ask", json={"question": "What is the FID?"})
    assert r.status_code == 200 and r.json()["answer"].startswith("It is 3.17")


def test_ask_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_sse_stream(client):
    with client.stream("POST", "/ask", json={"question": "What is the FID?", "stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    events = [json.loads(line[5:]) for line in body.splitlines() if line.startswith("data:")]
    assert [e["type"] for e in events] == ["route", "token", "token", "final"]


def test_sources_image_and_json(client):
    r = client.get("/sources/p1:fig1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    r = client.get("/sources/p1:fig1", params={"format": "json"})
    assert r.json()["citation"] == "[p1, p.2, Fig.1]"
    assert client.get("/sources/p1:t1").json()["text"] == "hello"
    assert client.get("/sources/nope").status_code == 404


def test_papers_health_metrics(client):
    assert client.get("/papers").json()[0]["paper_id"] == "p1"
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["index"] == {"text": 1, "figure": 1, "table": 0}
    m = client.get("/metrics")
    assert m.status_code == 200 and "scholarlens_node_latency_seconds" in m.text

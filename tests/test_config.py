from scholarlens.config import load_settings


def test_loads_yaml_and_resolves_paths():
    s = load_settings()
    assert s.retrieval.mode in {"dense", "bm25", "hybrid"}
    assert s.p.pdf_dir.is_absolute()


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "openai_compatible")
    monkeypatch.setenv("SCHOLARLENS_RETRIEVAL__RERANK", "false")
    monkeypatch.setenv("SCHOLARLENS_RETRIEVAL__MODALITIES", "[text]")
    s = load_settings()
    assert s.llm.backend == "openai_compatible"
    assert s.retrieval.rerank is False
    assert s.retrieval.modalities == ["text"]


def test_with_overrides_is_a_copy():
    s = load_settings()
    s2 = s.with_overrides({"retrieval.mode": "bm25", "agent.verifier": "none"})
    assert s2.retrieval.mode == "bm25" and s2.agent.verifier == "none"
    assert s.retrieval.mode != "bm25" or s is not s2

"""Router schema, citation parser, verifier logic and memory - no models or LLM needed."""

import pytest
from pydantic import ValidationError

from scholarlens.agent.citations import parse_citations, resolve, split_claims, strip_citations
from scholarlens.agent.graph import format_context, heuristic_route
from scholarlens.agent.memory import ConversationStore
from scholarlens.agent.schemas import JudgeVerdicts, RouteDecision
from scholarlens.agent.verifier import Verifier
from scholarlens.config import load_settings
from scholarlens.ingest.schema import Unit
from scholarlens.llm import extract_json


def U(uid, page, modality="text", fig=None, text="", page_end=None, paper="2006.11239"):
    return Unit(
        id=uid,
        paper_id=paper,
        title="DDPM",
        modality=modality,
        page=page,
        page_end=page_end,
        figure_id=fig,
        text=text,
        caption=text,
        markdown=text,
    )


# ----------------------------------------------------------------- router schema
def test_router_schema_valid_and_modalities_normalised():
    r = RouteDecision.model_validate(
        {"query_type": "figure_question", "modalities": ["Figures", "text"], "needs_decomposition": False}
    )
    assert r.modalities == ["figure", "text"]
    assert r.effective_modalities() == ["figure", "text"]


def test_router_schema_rejects_unknown_type():
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"query_type": "weather", "modalities": []})
    with pytest.raises(ValidationError):
        RouteDecision.model_validate({"query_type": "factual_text", "modalities": ["audio"]})


def test_router_defaults_and_text_always_added():
    assert RouteDecision(query_type="table_lookup").effective_modalities() == ["table", "text"]
    assert RouteDecision(query_type="figure_question", modalities=["figure"]).effective_modalities() == [
        "figure",
        "text",
    ]
    assert RouteDecision(query_type="out_of_scope").effective_modalities() == []


def test_heuristic_router():
    assert heuristic_route("What does Figure 3 show?").query_type == "figure_question"
    assert heuristic_route("What FID does DDPM get on CIFAR10?").query_type == "table_lookup"
    assert heuristic_route("Compare PANet and PFENet").query_type == "comparison_multi_paper"
    assert heuristic_route("best pasta recipe?").query_type == "out_of_scope"
    assert heuristic_route("Why does the forward process add Gaussian noise?").query_type == "factual_text"


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"query_type": "factual_text"} hope that helps') == {
        "query_type": "factual_text"
    }
    with pytest.raises(ValueError):
        extract_json("no json here")
    assert JudgeVerdicts.model_validate(extract_json('{"verdicts": [true, false]}')).verdicts == [True, False]


# ---------------------------------------------------------------- citations
def test_parse_citations_formats():
    cs = parse_citations(
        "FID is 3.17 [2006.11239, p.5, Table 1]. Samples [2006.11239, p. 6, Figure 3; 2112.10752, page 4]."
    )
    assert [(c.paper_id, c.page, c.figure_id) for c in cs] == [
        ("2006.11239", 5, "Table 1"),
        ("2006.11239", 6, "Fig.3"),
        ("2112.10752", 4, None),
    ]
    assert cs[0].tag() == "[2006.11239, p.5, Table 1]"


def test_parse_citations_ignores_non_citations():
    assert parse_citations("as in [12] and [Ho et al.] and [x]") == []
    assert parse_citations("[arXiv:2006.11239v2, p.3]")[0].paper_id == "2006.11239"
    assert parse_citations("[fixture.0001, p.1, Fig. 1]")[0].figure_id == "Fig.1"


def test_strip_and_split_claims():
    ans = "DDPM uses 1000 steps [2006.11239, p.5]. It reaches FID 3.17 [2006.11239, p.5, Table 1].\n- Short. [2006.11239, p.2]"
    claims = split_claims(ans)
    assert len(claims) == 2
    assert strip_citations(claims[0].text) == "DDPM uses 1000 steps."
    assert claims[1].citations[0].figure_id == "Table 1"
    # bare citation fragment attaches to previous claim
    claims = split_claims("The schedule is linear from 0.0001 to 0.02.\n[2006.11239, p.5]")
    assert len(claims) == 1 and claims[0].citations[0].page == 5


def test_uncited_sentences_inherit_neighbouring_citations():
    ans = "Figure 5 shows rate vs distortion [2006.11239, p.7, Fig.5]. The x-axis is the number of steps. The rate rises very late."
    claims = split_claims(ans)
    assert [c.inherited for c in claims] == [False, True, True]
    assert all(c.citations[0].figure_id == "Fig.5" for c in claims)
    first_uncited = split_claims(
        "An opening sentence without a source here. Then a cited one [2006.11239, p.2]."
    )
    assert first_uncited[0].inherited and first_uncited[0].citations[0].page == 2
    assert not split_claims("Nothing is cited in this whole answer at all.")[0].citations


def test_numeric_citations_become_exact_tags():
    from scholarlens.agent.citations import numeric_to_tags

    units = [U("a", 4), U("b", 5, "table", "Table 1"), U("c", 6, "figure", "Fig.3")]
    out = numeric_to_tags("FID is 3.17 [2]. Samples look good [1, 3]. Bad ref [9]. Year [2020].", units)
    assert "FID is 3.17 [2006.11239, p.5, Table 1]." in out
    assert "[2006.11239, p.4] [2006.11239, p.6, Fig.3]" in out
    assert "[9]" not in out and "[2020]" in out


def test_resolve_citation_to_units():
    units = [U("a", 4, page_end=5), U("b", 5, "table", "Table 1"), U("c", 6, "figure", "Fig.3")]
    assert resolve(parse_citations("[2006.11239, p.5, Table 1]")[0], units).id == "b"  # type: ignore[union-attr]
    assert resolve(parse_citations("[2006.11239, p.6, Fig.3]")[0], units).id == "c"  # type: ignore[union-attr]
    assert resolve(parse_citations("[2006.11239, p.5]")[0], units).id == "a"  # type: ignore[union-attr]
    assert resolve(parse_citations("[2006.11239, p.9]")[0], units) is None
    assert resolve(parse_citations("[1111.11111, p.5]")[0], units) is None


def test_format_context_contains_exact_tags():
    ctx = format_context([U("a", 4, text="hello world"), U("b", 5, "table", "Table 1", text="| a |")])
    assert (
        "[1] DDPM (2006.11239, p.4)" in ctx
        and "[2] DDPM (2006.11239, p.5, Table 1)" in ctx
        and "(TABLE)" in ctx
    )


# ----------------------------------------------------------------- verifier
class FakeLLM:
    def __init__(self, verdicts):
        self.verdicts = verdicts
        self.calls = 0

    def chat_json(self, messages, schema, **kw):
        self.calls += 1

        class R:
            prompt_tokens = 10
            completion_tokens = 2

        return schema(verdicts=self.verdicts), R()


def _verifier(monkeypatch, mode, llm=None, scores=None):
    s = load_settings(overrides={"agent.verifier": mode, "agent.nli_entail_threshold": 0.5})
    v = Verifier(s, llm, mode)
    scores = scores or {}
    monkeypatch.setattr(v, "_nli_score", lambda claim, unit: scores.get(unit.id, 0.0))
    return v


def test_verifier_nli_scores_claims(monkeypatch):
    units = [U("a", 4, text="x"), U("b", 5, "table", "Table 1", text="y")]
    v = _verifier(monkeypatch, "nli", scores={"a": 0.9, "b": 0.1})
    ans = "Claim one is long enough [2006.11239, p.4]. Claim two is also long [2006.11239, p.5, Table 1]. Uncited claim has no source."
    res, _ = v.verify(ans, units)
    assert res.n_claims == 3
    # the uncited 3rd sentence inherits Table 1 (score 0.1) and stays unsupported
    assert [c.supported for c in res.claims] == [True, False, False]
    assert res.claims[2].inherited
    assert res.faithfulness == pytest.approx(1 / 3, abs=1e-3)
    assert res.citation_accuracy == pytest.approx(0.5)  # explicit citations only


def test_verifier_hybrid_falls_back_to_llm_for_tables(monkeypatch):
    units = [U("a", 4, text="x"), U("b", 5, "table", "Table 1", text="y")]
    llm = FakeLLM([True])
    v = _verifier(monkeypatch, "hybrid", llm, scores={"a": 0.9, "b": 0.1})
    res, toks = v.verify(
        "Claim one is long enough [2006.11239, p.4]. Claim two is also long [2006.11239, p.5, Table 1].",
        units,
    )
    assert llm.calls == 1 and toks == (10, 2)
    assert [c.supported for c in res.claims] == [True, True]
    assert res.claims[1].method == "nli+llm"
    assert res.faithfulness == 1.0 and res.citation_accuracy == 1.0


def test_verifier_hybrid_does_not_judge_text_claims(monkeypatch):
    llm = FakeLLM([True])
    v = _verifier(monkeypatch, "hybrid", llm, scores={"a": 0.2})
    res, _ = v.verify("A text claim that NLI rejects [2006.11239, p.4].", [U("a", 4, text="x")])
    assert llm.calls == 0 and res.faithfulness == 0.0


def test_verifier_empty_answer():
    s = load_settings()
    res, _ = Verifier(s, None, "nli").verify("", [])
    assert res.n_claims == 0 and res.faithfulness == 0.0


# ------------------------------------------------------------------- memory
def test_memory_keeps_last_turns():
    m = ConversationStore(max_turns=2)
    for i in range(3):
        m.add("s", f"q{i}", f"a{i}")
    h = m.history("s")
    assert [x["content"] for x in h] == ["q1", "a1", "q2", "a2"]
    assert m.history(None) == [] and m.history("other") == []

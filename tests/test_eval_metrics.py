import pytest

from scholarlens.eval.dataset import DatasetBuilder
from scholarlens.eval.metrics import gold_hits, is_relevant, mrr, ndcg_at_k, recall_at_k, retrieval_scores
from scholarlens.eval.runner import summarize_system
from scholarlens.ingest.schema import Unit


def U(uid, paper, page, modality="text", fig=None, page_end=None):
    return Unit(
        id=uid,
        paper_id=paper,
        title="T",
        modality=modality,
        page=page,
        page_end=page_end,
        figure_id=fig,
        text="x",
    )


GOLD_TEXT = {"paper_id": "A", "page": 5, "figure_id": None, "modality": "text"}
GOLD_FIG = {"paper_id": "A", "page": 7, "figure_id": "Fig.2", "modality": "figure"}


def test_relevance_rules():
    assert is_relevant(U("1", "A", 4, page_end=6), GOLD_TEXT)
    assert not is_relevant(U("2", "A", 6), GOLD_TEXT)
    assert not is_relevant(U("3", "B", 5), GOLD_TEXT)
    assert not is_relevant(U("4", "A", 5, "table", "Table 1"), GOLD_TEXT)  # text gold needs a text unit
    assert is_relevant(U("5", "A", 7, "figure", "Fig.2"), GOLD_FIG)
    assert not is_relevant(U("6", "A", 7, "figure", "Fig.3"), GOLD_FIG)


def test_rank_metrics():
    units = [U("x", "B", 1), U("y", "A", 5), U("z", "A", 7, "figure", "Fig.2")]
    assert gold_hits(units, [GOLD_TEXT, GOLD_FIG]) == [2, 3]
    assert recall_at_k([2, 3], 1) == 0 and recall_at_k([2, 3], 2) == 0.5 and recall_at_k([2, None], 10) == 0.5
    assert mrr(units, [GOLD_TEXT, GOLD_FIG]) == pytest.approx(0.5)
    # dcg = 1/log2(3) + 1/log2(4); idcg = 1 + 1/log2(3)
    assert ndcg_at_k(units, [GOLD_TEXT, GOLD_FIG]) == pytest.approx(
        (1 / 1.5849625 + 0.5) / (1 + 1 / 1.5849625), rel=1e-4
    )
    # duplicates of the same gold do not earn extra credit
    assert ndcg_at_k([U("a", "A", 5), U("b", "A", 5)], [GOLD_TEXT]) == pytest.approx(1.0)
    s = retrieval_scores(units, [GOLD_TEXT], [1, 3])
    assert s == {
        "recall@1": 0.0,
        "recall@3": 1.0,
        "mrr": 0.5,
        "ndcg@10": pytest.approx(1 / 1.5849625, rel=1e-4),
    }


def test_summarize_system_abstention_metrics():
    rows = [
        {
            "id": "1",
            "modality": "text",
            "abstained": False,
            "retries": 0,
            "latency_s": 10,
            "tokens": 100,
            "route": "factual_text",
            "correctness": 1.0,
        },
        {
            "id": "2",
            "modality": "text",
            "abstained": True,
            "retries": 2,
            "latency_s": 30,
            "tokens": 300,
            "route": "factual_text",
            "correctness": 0.0,
        },
        {
            "id": "3",
            "modality": "unanswerable",
            "abstained": True,
            "retries": 0,
            "latency_s": 2,
            "tokens": 50,
            "route": "out_of_scope",
            "difficulty": "out_of_scope",
        },
        {
            "id": "4",
            "modality": "unanswerable",
            "abstained": False,
            "retries": 1,
            "latency_s": 20,
            "tokens": 200,
            "route": "factual_text",
            "difficulty": "not_in_corpus",
        },
    ]
    out = summarize_system(rows)
    assert out["system"]["abstention_precision"] == 0.5
    assert out["system"]["abstention_recall_unanswerable"] == 0.5
    assert out["system"]["verifier_retry_rate"] == 0.5
    assert out["overall"]["correctness"] == 0.5 and out["overall"]["n"] == 2


def test_dataset_heuristics():
    base = {
        "gold_answer": "3.17",
        "modality": "text",
        "_paper_names": ["DDPM (Denoising Diffusion Probabilistic Models)"],
    }
    assert DatasetBuilder.heuristic_ok(base | {"question": "What FID does DDPM report on CIFAR10?"})[0]
    assert not DatasetBuilder.heuristic_ok(
        base | {"question": "What FID does this paper report on CIFAR10?"}
    )[0]
    assert not DatasetBuilder.heuristic_ok(base | {"question": "FID?"})[0]
    cmp = {
        "gold_answer": "a",
        "modality": "comparison",
        "_paper_names": ["PANet (PANet: x)", "PFENet (Prior Guided)"],
    }
    assert not DatasetBuilder.heuristic_ok(
        cmp | {"question": "How does PANet build prototypes compared to others?"}
    )[0]
    assert DatasetBuilder.heuristic_ok(
        cmp | {"question": "How do PANet and PFENet differ in using support masks?"}
    )[0]

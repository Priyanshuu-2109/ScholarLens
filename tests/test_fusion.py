import pytest

from scholarlens.retrieve.fusion import reserve_per_group, rrf


def test_rrf_matches_formula():
    out = dict(rrf([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert out["d"] == pytest.approx(1 / 63)


def test_rrf_order_rewards_agreement():
    ranked = [d for d, _ in rrf([["a", "b", "c"], ["b", "c", "a"], ["b", "a"]], k=60)]
    assert ranked[0] == "b"


def test_rrf_ignores_duplicates_within_list_and_handles_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []
    out = dict(rrf([["a", "a", "b"]], k=10))
    assert out["a"] == pytest.approx(1 / 11)
    assert out["b"] == pytest.approx(1 / 13)


def test_rrf_weights():
    out = dict(rrf([["a"], ["b"]], k=0, weights=[2.0, 1.0]))
    assert out["a"] == pytest.approx(2.0) and out["b"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 2.0])


def test_rrf_deterministic_tie_break():
    # a and x both have one rank-1 appearance -> tie on score and best rank -> first seen wins
    assert [d for d, _ in rrf([["a"], ["x"]])] == ["a", "x"]


def test_reserve_per_group_guarantees_minimum():
    ranked = [(f"t{i}", 1.0 - i * 0.01) for i in range(10)] + [("f1", 0.1), ("f2", 0.05)]
    group = {d: ("figure" if d.startswith("f") else "text") for d, _ in ranked}
    out = reserve_per_group(ranked, group, n=5, min_per_group={"figure": 1})
    ids = [d for d, _ in out]
    assert len(ids) == 5 and "f1" in ids and "f2" not in ids
    assert ids[:4] == ["t0", "t1", "t2", "t3"]  # original relative order preserved


def test_reserve_per_group_when_group_missing():
    ranked = [("t1", 0.9), ("t2", 0.8)]
    out = reserve_per_group(ranked, {"t1": "text", "t2": "text"}, n=5, min_per_group={"figure": 2})
    assert [d for d, _ in out] == ["t1", "t2"]

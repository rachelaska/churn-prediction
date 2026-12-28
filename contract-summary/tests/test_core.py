import pytest
from contract_summary.core import chunks, overlap_f1, demo_contracts, evaluate, offline_summary


def test_chunks():
    assert chunks("a b c d e", 3, 1) == ["a b c", "c d e"]
    assert chunks("") == []
    with pytest.raises(ValueError):
        chunks("a", 2, 2)


def test_metrics():
    assert overlap_f1("a b", "a b") == 1
    assert overlap_f1("a", "b") == 0
    row = evaluate(demo_contracts()[0], "demo", offline_summary)
    assert 0 <= row["reference_f1"] <= 1
    assert row["seconds"] >= 0

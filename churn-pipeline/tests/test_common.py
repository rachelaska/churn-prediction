import pytest

from churn.common import economics, FEATURES, feature_sql


def test_threshold(monkeypatch):
    monkeypatch.setenv("ACTION_COST", "5")
    monkeypatch.setenv("CHURN_LOSS", "50")
    monkeypatch.setenv("ACTION_EFFECTIVENESS", "0.5")
    assert economics()[-1] == pytest.approx(0.2)


def test_invalid_economics(monkeypatch):
    monkeypatch.setenv("ACTION_EFFECTIVENESS", "0")
    with pytest.raises(ValueError):
        economics()


def test_feature_names_present():
    sql = feature_sql()
    assert all(name in sql for name in FEATURES)

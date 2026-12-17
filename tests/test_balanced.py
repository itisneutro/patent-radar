"""Проверка V4 без локальных весов."""
from types import SimpleNamespace

import pytest

from app.api import balanced
from app.api.multiview import MultiPipeline
from app.api.semantic import SemanticUnavailable

PIPE = balanced.BalancedPipeline
QUESTION = "Клапан открывает канал подачи жидкости"
SPAN = "Контроллер соединён с датчиком. Клапан открывает канал подачи жидкости."


@pytest.mark.parametrize("query,missing", [
    ("Не только измерять давление, но и открывать канал", False),
    ("НЕ   ТОЛЬКО регистрировать событие, но и передавать сведения", False),
    ("Передавать показания только радиосигналом", True),
    ("Передавать не только звук, но данные только радиосигналом", True),
    ("Вода проходит исключительно через клапан", False),
    ("Запускать именно после проверки давления", True),
])
def test_constraints(query, missing):
    assert PIPE.missing(None, query, SPAN) == missing


def test_baseline_kept():
    query = "Устройство не только фиксирует вибрацию, но и открывает клапан"
    assert MultiPipeline.missing(query, SPAN)
    assert not PIPE.missing(None, query, SPAN)


@pytest.mark.parametrize("s,b,expected", [
    (-2, None, -2), (-2.01, -3, -2.7525), (-5, -3, -3.5), (-6, -4, -4.5), (1, None, 1)
])
def test_selective_second_pass(monkeypatch, s, b, expected):
    calls = []

    def score(*args):
        calls.append(args)
        return s if len(calls) == 1 else b

    monkeypatch.setattr(balanced, "pair", score)
    trace = {}
    value = PIPE.check_pair(None, None, QUESTION, SPAN, trace)
    assert len(calls) == (1 if b is None else 2)
    assert trace["cascade"] == [(s, b)]
    assert value == pytest.approx(expected)


def test_contradiction_skips_models(monkeypatch):
    monkeypatch.setattr(balanced, "pair", lambda *args: pytest.fail("вызов модели"))
    assert PIPE.check_pair(None, None, "Запуск автоматически", "Запуск только вручную", {}) is None


def test_neighbor_keeps_source_spacing():
    text = "Сведения о приборе. " * 120 + SPAN.replace(". ", ".   ")
    result = balanced.connected(text, "Гидравлика", QUESTION, "")
    assert result in text and len(result) <= 1600
    assert "датчиком.   Клапан" in result


@pytest.mark.parametrize("text", ["", "Клапан [OTHER].", "Другой источник.", "Клапан" * 300])
def test_no_fabricated_support(text):
    with pytest.raises(SemanticUnavailable):
        balanced.connected(text, "", QUESTION, "")


def test_recheck_selected_evidence():
    item = SimpleNamespace(abstract=SPAN, title="Подача жидкости", id="DOC-1")
    pipe = object.__new__(PIPE)
    with pytest.raises(SemanticUnavailable):
        pipe.select(item, QUESTION + " только посредством мотора", "", {})
    trace = {}
    assert pipe.select(item, QUESTION, "", trace) == [SPAN]
    assert set(trace["claims"]) == {item.id}

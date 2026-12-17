"""Проверка генерации и границ источника без сети."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.api import grounded_rag as rag
from app.api.answer import ANSWER_DISCLAIMER

SOURCE = "Насос подаёт воду в резервуар. Клапан открывает канал подачи жидкости."
IDEA = "Как работает канал подачи жидкости?"
GOOD = "Канал подачи жидкости"


@pytest.mark.parametrize("text", [
    "Подача жидкости и охлаждение космической станции", "Канал для насоса",
    "[X-123] Канал подачи жидкости", "Канал подачи 40 литров жидкости",
    "Канал подачи жидкости\nНе аналог", "Канал без подачи жидкости",
    "", None, "<think>Канал подачи жидкости</think>", "Канал подачи жидкости «»",
])
def test_unfounded(text):
    assert not rag.supported(text, SOURCE)


def transport(obj, reason="stop", count=300):
    def handle(request):
        data = json.loads(request.content)
        assert request.url.path == "/api/chat"
        assert data["options"]["temperature"] == 0
        prompt = json.loads(data["messages"][-1]["content"])
        assert prompt["идея"] == IDEA
        assert prompt["рефераты"]["2"] == SOURCE
        assert data["format"]["required"] == list(prompt["рефераты"])
        return httpx.Response(200, json=dict(done_reason=reason, prompt_eval_count=count,
                                             message=dict(content=json.dumps(obj))))
    return httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("obj,reason,count", [
    ({"2": GOOD}, "length", 100), ({"2": GOOD}, "stop", 8192),
    ({"2": GOOD, "3": GOOD}, "stop", 40), ([], "stop", 40), ({"2": 1}, "stop", 40)
])
def test_short_or_wrong_response(obj, reason, count):
    with transport(obj, reason, count) as client:
        assert rag.explain(client, IDEA, {"2": SOURCE}) == {}


def test_cross_document():
    with transport({"2": GOOD, "4": GOOD}) as client:
        assert rag.explain(client, IDEA, {"2": SOURCE, "4": "Вентилятор подаёт воздух."}) == {"2": GOOD}


@pytest.mark.parametrize("score,second,expected", [(-2, None, True), (-3, -2.5, True), (-3, -3, False)])
def test_disagreement(score, second, expected):
    assert rag.confirm(IDEA, "Измерение температуры воздуха", score, second) == expected
    assert rag.confirm(IDEA, SOURCE, score, second)
    assert not rag.confirm("Устройство без насоса", SOURCE, score, second)


@pytest.mark.parametrize("reason", [GOOD, "", None])
def test_order_and_degradation(reason):
    items = [SimpleNamespace(id=k, title="Подача", abstract=SOURCE) for k in ("A", "B")]
    trace = dict(accepted={"B": [SOURCE]}, cascade=[(1, None)],
                 checks=[("A", 0, None), ("B", 1, 1)])
    with transport({"2": reason}) as client:
        if reason is None:
            client.close()
            def fail(*args, **kwargs):
                raise httpx.ReadTimeout("timeout")
            client.post = fail
        answer = rag.RagPipeline.enrich(None, client, IDEA, items, trace)
    assert answer.index("[A] Не аналог.") < answer.index("[B] Аналог.")
    assert answer.endswith(ANSWER_DISCLAIMER)
    assert answer.count(SOURCE) == 1
    assert (rag.FALLBACK in answer) == (not reason)
    assert ("Сходство — " + GOOD in answer) == bool(reason)
    assert bool(trace.get("generation_failed")) == (reason is None)
    assert set(trace["features"]) == {"A", "B"}

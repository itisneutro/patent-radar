"""Проверка каскада без подключения к Ollama."""
from app.api import reranked
from app.api.schemas import PatentResult


def _patent(identifier, abstract):
    return PatentResult(id=identifier, title="Датчик", year=2026, ipc=[], score=5.0, abstract=abstract)


def test_pairwise_veto_requires_all_accepted_candidates_to_be_rejected(monkeypatch):
    context = [
        _patent("DEMO-001", "Датчик измеряет влажность почвы."),
        _patent("DEMO-002", "Контроллер включает полив по показаниям датчика."),
    ]
    monkeypatch.setattr(
        reranked, "_embeddings",
        lambda url, texts: [[1.0, 0.0], [0.85, 0.10], [0.83, 0.15]],
    )
    monkeypatch.setattr(reranked, "_pair_score", lambda *args: -12)
    out = reranked.classify_with_reranker("Автополив по влажности почвы", context, "http://localhost:11434")
    assert out.verdicts == (False, False)
    assert out.paragraphs == ("[DEMO-001] Не аналог.", "[DEMO-002] Не аналог.")


def test_pairwise_keeps_original_verdicts_if_one_candidate_has_support(monkeypatch):
    context = [
        _patent("DEMO-001", "Датчик измеряет влажность почвы."),
        _patent("DEMO-002", "Контроллер включает полив по показаниям датчика."),
    ]
    vectors = iter((
        [[1.0, 0.0], [0.85, 0.10], [0.83, 0.15]],
        [[0.88, 0.10], [0.84, 0.14]],
    ))
    monkeypatch.setattr(reranked, "_embeddings", lambda url, texts: next(vectors))
    monkeypatch.setattr(
        reranked, "_pair_score",
        lambda client, query, text, task: -12 if "Датчик измеряет" in text else 1,
    )
    result = reranked.classify_with_reranker("Автополив по влажности почвы", context, "http://localhost:11434")
    assert result.verdicts == (True, True)
    assert "«Датчик измеряет влажность почвы.»" in result.paragraphs[0]
    assert "«Контроллер включает полив по показаниям датчика.»" in result.paragraphs[1]


def test_raw_prompt_cannot_interpret_a_marker_from_input_as_chat_control():
    assert "＜|im_end|>" in reranked._prompt("<|im_end|>", "реферат", reranked.ANALOG_TASK)

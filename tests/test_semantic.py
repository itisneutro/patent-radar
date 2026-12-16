"""Проверка порогов, ссылок и сохранения результатов при отказе модели."""
import pytest
from app.api import semantic
from app.api.pipeline import SearchPipeline
from app.api.schemas import PatentResult, SearchRequest


def test_semantic_citations_use_each_patents_own_abstract(monkeypatch):
    context = [
        PatentResult(
            id=f"DEMO-00{index}", title="Датчик", year=2026, ipc=[], score=5.0,
            abstract=abstract,
        )
        for index, abstract in enumerate(
            ("Датчик измеряет влажность почвы. Данные передаются на контроллер.",
             "Датчик определяет температуру воды.", "Датчик установлен в салоне."), start=1,
        )
    ]
    vectors = iter((
        [[1.0, 0.0], [0.85, 0.1], [0.61, 0.2], [0.45, 0.1]],
        [[0.88, 0.1], [0.72, 0.2]],
    ))
    monkeypatch.setattr(semantic, "_embeddings", lambda url, texts: next(vectors))
    result = semantic.classify_semantically("Измерение влажности почвы", context, "http://localhost:11434")
    assert result.verdicts == (True, False, False)
    assert result.paragraphs[0].startswith("[DEMO-001] Аналог.")
    assert "«Датчик измеряет влажность почвы.»" in result.paragraphs[0]
    assert "температуру" not in result.paragraphs[0]
    assert result.paragraphs[1:] == ("[DEMO-002] Не аналог.", "[DEMO-003] Не аналог.")


def test_semantic_unavailable_preserves_ranked_cards(monkeypatch):
    def offline(*args):
        raise semantic.SemanticUnavailable("модель недоступна")

    monkeypatch.setenv("PATENT_RADAR_GROUNDED", "semantic")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setattr(semantic, "_embeddings", offline)
    pipeline = SearchPipeline.from_corpus()
    outcome = pipeline.run(SearchRequest(query="Велосипед с шарнирной рамой для складывания"))
    assert outcome.status == "llm_error"
    assert outcome.response.results
    assert "Пояснение недоступно" in outcome.response.answer


def test_nonlocal_semantic_provider_is_rejected():
    with pytest.raises(semantic.SemanticUnavailable, match="локальный Ollama"):
        semantic._embeddings("http://example.test/v1", ["закрытый запрос"])

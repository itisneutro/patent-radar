from app.api.answer import check_reply
from app.api.grounded import ground_explanation
from app.api.schemas import PatentResult


def test_grounding_copies_own_abstract_instead_of_model_assertions():
    patent = PatentResult(
        id="DEMO-001", title="Контроль влажности почвы", year=2026, ipc=[], score=5.0,
        abstract="Устройство измеряет влажность почвы. Датчик расположен вблизи корней.",
    )
    checked = check_reply("[DEMO-001] Аналог. Датчик имеет лазер и измеряет влажность.", [patent.id])
    grounded = ground_explanation(checked, [patent], "Как измерить влажность почвы возле корней?")
    assert grounded.verdicts == (True,)
    assert grounded.paragraphs[0].startswith("[DEMO-001] Аналог.")
    assert "«Устройство измеряет влажность почвы.»" in grounded.paragraphs[0]
    assert "лазер" not in grounded.paragraphs[0]


def test_grounding_keeps_explicit_negatives_and_drops_unknown_verdicts():
    context = [
        PatentResult(id=identifier, title="Датчик", year=2026, ipc=[], score=5.0, abstract="Датчик почвы.")
        for identifier in ("DEMO-001", "DEMO-002")
    ]
    checked = check_reply(
        "[DEMO-001] Не аналог. Измеряет температуру.\n\n[DEMO-002] Может быть схож.",
        [patent.id for patent in context],
    )
    grounded = ground_explanation(checked, context, "Измерение влажности")
    assert grounded.verdicts == (False,)
    assert grounded.paragraphs == ("[DEMO-001] Не аналог.",)

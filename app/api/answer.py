"""Проверка ответа модели и сборка поля answer по spec/tech/architecture.md, разделы 4.5 и 8."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from app.llm.prompts import verdict

#: Последний абзац answer при непустой выдаче; его добавляет API.
ANSWER_DISCLAIMER: Final = (
    "Это первичный поиск аналогов, а не юридическое заключение о новизне или патентоспособности."
)

#: answer при пустой выдаче; LLM в этом случае не вызывается.
NO_RESULTS_ANSWER: Final = (
    "Похожих патентов в корпусе не найдено. Опишите идею иначе: назначение, из чего "
    "состоит и как работает, — или ослабьте фильтры по году и МПК."
)

#: Вводный абзац, когда модель нашла хотя бы один аналог (или не дала вердикта).
ANSWER_INTRO: Final = (
    "Языковая модель сравнила вашу идею с рефератами первых найденных патентов: ниже "
    "для каждого — аналог это или нет, что общего и чем отличается."
)

#: Вводный абзац, когда у всех патентов из промпта вердикт «Не аналог.».
NO_ANALOGS_INTRO: Final = (
    "Аналогов в корпусе не найдено: по оценке языковой модели, ни один из первых "
    "найденных патентов не совпадает с вашей идеей по назначению. Ниже — для чего "
    "они предназначены."
)

#: Первый абзац answer, когда пояснения нет: модель недоступна или ответ не прошёл проверку.
LLM_UNAVAILABLE_ANSWER: Final = (
    "Пояснение недоступно: языковая модель не ответила. Список похожих патентов ниже."
)

#: Начало вводного абзаца, если в выдаче есть демо-записи (AGENTS.md, раздел 7).
DEMO_NOTE: Final = (
    "Демонстрационные данные: записи DEMO-… придуманы для прототипа и не описывают "
    "реальные патенты."
)

#: Одиночная ссылка или группа ссылок в сыром ответе.
_CITATION_PATTERN: Final = r"\[+([^\[\]]+)\]+"
CITATION: Final = re.compile(_CITATION_PATTERN)
_CITATION_SEPARATOR: Final = re.compile(r"\s*[,;]\s*")

#: Ссылка в начале строки открывает блок. Группу нельзя приписать одному патенту.
_LEAD: Final = re.compile(r"^(?:[-*•]\s+|\d+[.)]\s+)?[*_]*" + _CITATION_PATTERN + r"[*_]*\s*[:.—–-]?\s*")

#: Отдельный вердикт в начале предложения, с допустимым знаком или в конце текста.
_SENTENCE_START: Final = r"(?:^|(?<=[.!?])\s+)"
_VERDICT_MARKER: Final = re.compile(
    _SENTENCE_START + r"((?:не\s+)?аналог)(?=\s*(?:\.(?!\.)|[:—–]|-(?=\s|$)|$))", re.IGNORECASE
)
_DENIAL: Final = re.compile(
    _SENTENCE_START + r"(?:однако\s+)?(?:(?:патент|изобретение|устройство|способ|он[ао]?)\s+)?"
    r"не\s+решает\s+задачу\s+идеи\b",
    re.IGNORECASE,
)

#: Выделение Markdown, которое модель иногда добавляет вопреки промпту.
_EMPHASIS: Final = re.compile(r"\*\*|__")

#: Пробел перед знаком препинания, который остаётся на месте убранной ссылки.
_SPACE_BEFORE_PUNCTUATION: Final = re.compile(r"\s+([.,;:!?)])")


@dataclass(frozen=True)
class CheckedAnswer:
    """Результат проверки ответа модели.

    Attributes:
        paragraphs: абзацы о патентах в порядке выдачи, каждый начинается с «[ID] ».
        verdicts: вердикт каждого абзаца: True — «Аналог.», False — «Не аналог.», None — нет.
        removed_ids: id из ответа модели, которых не было в промпте (их ссылки убраны).
    """

    paragraphs: tuple[str, ...]
    verdicts: tuple[bool | None, ...]
    removed_ids: tuple[str, ...]


def check_reply(reply: str, context_ids: Sequence[str], *, truncated: bool = False) -> CheckedAnswer:
    """Проверяет ссылки и вердикты, затем упорядочивает пояснения по выдаче.

    Args:
        reply: текст ответа модели.
        context_ids: id патентов, переданных в промпт, в порядке выдачи.
        truncated: сервер оборвал генерацию; последний блок отбрасывается.

    Example:
        >>> checked = check_reply(
        ...     "Сравнение:\\n\\n**[DEMO-002]** Аналог. Полив по датчику.\\n"
        ...     "[DEMO-009] Аналог. Такого патента в промпте нет.\\n\\n"
        ...     "[DEMO-001] Не аналог.\\n\\nЭто датчик почвы [DEMO-009].",
        ...     ["DEMO-001", "DEMO-002"],
        ... )
        >>> checked.paragraphs
        ('[DEMO-001] Не аналог. Это датчик почвы.', '[DEMO-002] Аналог. Полив по датчику.')
        >>> checked.verdicts, checked.removed_ids
        ((False, True), ('DEMO-009',))
    """
    allowed = set(context_ids)
    removed: list[str] = []
    found: dict[str, tuple[str, bool | None]] = {}
    seen_verdicts: dict[str, set[bool | None]] = {}
    conflicts: set[str] = set()

    def filter_citation(match: re.Match[str]) -> str:
        ids = _CITATION_SEPARATOR.split(match.group(1).strip())
        removed.extend(cited for cited in ids if cited not in allowed)
        return ", ".join(f"[{cited}]" for cited in ids if cited in allowed)

    blocks = _patent_blocks(reply)
    if truncated and blocks:
        blocks.pop()
    for label, lines in blocks:
        ids = _CITATION_SEPARATOR.split(label.strip())
        removed.extend(cited for cited in ids if cited not in allowed)
        if len(ids) != 1 or ids[0] not in allowed:
            continue
        patent_id = ids[0]
        text = " ".join(" ".join(lines).split())
        markers = list(_VERDICT_MARKER.finditer(text))
        directions = seen_verdicts.setdefault(patent_id, set())
        directions.update(verdict(marker.group(1)) for marker in markers)
        leading = verdict(markers[0].group(1)) if markers and markers[0].start() == 0 else None
        if len(directions) > 1 or (leading is True and _DENIAL.search(text)):
            conflicts.add(patent_id)
        if patent_id in found:
            continue

        cleaned = CITATION.sub(filter_citation, text)
        if cleaned != text:
            cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", " ".join(cleaned.split()))
        if cleaned:
            found[patent_id] = (cleaned, leading)

    paragraphs: list[str] = []
    verdicts: list[bool | None] = []
    for patent_id in context_ids:
        if patent_id in found and patent_id not in conflicts:
            text, direction = found[patent_id]
            paragraphs.append(f"[{patent_id}] {text}")
            verdicts.append(direction)
    return CheckedAnswer(tuple(paragraphs), tuple(verdicts), tuple(dict.fromkeys(removed)))


def compose(intro: str, paragraphs: Sequence[str] = (), demo: bool = False) -> str:
    """Собирает answer: вводный абзац, абзацы о патентах и дисклеймер через пустую строку.

    demo=True — в выдаче есть демо-записи: вводный абзац начинается с DEMO_NOTE.
    """
    if demo:
        intro = f"{DEMO_NOTE} {intro}"
    return "\n\n".join([intro, *paragraphs, ANSWER_DISCLAIMER])


def _patent_blocks(reply: str) -> list[tuple[str, list[str]]]:
    """Собирает строки под каждой начальной ссылкой до следующей ссылки."""
    blocks: list[tuple[str, list[str]]] = []
    for raw_line in reply.splitlines():
        line = _EMPHASIS.sub("", raw_line).strip()
        line = re.sub(r"^#+\s*", "", line)
        lead = _LEAD.match(line)
        if lead is not None:
            blocks.append((lead.group(1), [line[lead.end():]]))
        elif line and blocks:
            blocks[-1][1].append(line)
    return blocks

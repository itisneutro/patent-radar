"""Build explanations from excerpts of the same abstracts used for verification."""
import re
from collections.abc import Sequence

from app.api.answer import CheckedAnswer
from app.api.schemas import PatentResult
from app.search.preprocess import preprocess

GROUNDED_INTRO = (
    "Языковая модель сравнила идею с рефератами первых найденных патентов. "
    "Для положительных вердиктов приведены фрагменты рефератов."
)
GROUNDED_NO_ANALOGS_INTRO = (
    "Аналогов в корпусе не найдено: по оценке языковой модели, ни один из первых "
    "найденных патентов не совпадает с вашей идеей по назначению."
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[А-ЯA-ZЁ])")
_CLAUSE_BOUNDARY = re.compile(r"(?<=;)\s+")
_EXCERPT_LENGTH = 600


def _evidence(abstract: str, query_words: set[str], title: str, rationale: str) -> str:
    """Rank contiguous source fragments by overlap with idea, rationale and title."""
    text = " ".join(abstract.split())
    if not text:
        return ""
    sentences = _SENTENCE_BOUNDARY.split(text)
    excerpts = [
        excerpt for sentence in sentences
        for excerpt in (_CLAUSE_BOUNDARY.split(sentence) if len(sentence) > _EXCERPT_LENGTH else [sentence])
    ]
    title_words = set(preprocess(title))
    rationale_words = set(preprocess(rationale))

    def overlap(excerpt: str) -> int:
        words = set(preprocess(excerpt))
        return 3 * len(words & query_words) + 2 * len(words & rationale_words) + len(words & title_words)

    ranking = sorted(range(len(excerpts)), key=lambda index: (-overlap(excerpts[index]), index))
    selected = [ranking[0]]
    if len(ranking) > 1:
        second = ranking[1]
        if overlap(excerpts[second]) and len(excerpts[ranking[0]]) + len(excerpts[second]) <= _EXCERPT_LENGTH:
            selected.append(second)
    return " ".join(f"«{excerpts[index]}»" for index in sorted(selected))


def ground_explanation(
    checked: CheckedAnswer, context: Sequence[PatentResult], query: str
) -> CheckedAnswer:
    """Preserve checked verdicts and publish only source text as evidence."""
    records = {patent.id: patent for patent in context}
    query_words = set(preprocess(query))
    paragraphs: list[str] = []
    verdicts: list[bool | None] = []
    for block, verdict in zip(checked.paragraphs, checked.verdicts):
        if verdict is None:
            continue
        lead, _, rationale = block.partition(" ")
        patent = records[lead[1:-1]]
        if verdict:
            evidence = _evidence(patent.abstract, query_words, patent.title, rationale)
            if not evidence:
                continue
            paragraphs.append(f"{lead} Аналог. Фрагменты реферата. {evidence}")
        else:
            paragraphs.append(f"{lead} Не аналог.")
        verdicts.append(verdict)
    return CheckedAnswer(tuple(paragraphs), tuple(verdicts), checked.removed_ids)

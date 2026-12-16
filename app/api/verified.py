"""Индивидуальная проверка назначения и выбор связного отрывка из реферата."""

import re
from collections.abc import Sequence

import httpx

from app.api.answer import CheckedAnswer
from app.api.reranked import ANALOG_TASK, _pair_score
from app.api.schemas import PatentResult
from app.api.semantic import INSTRUCTION, SemanticUnavailable, _embeddings, _similarity
from app.llm.client import is_loopback_url
from app.search.preprocess import preprocess

_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z])")
_UNSAFE = re.compile(r"\[|\]|<\||<[/]?(?:Query|Document|Instruct)>|\n\s*\n", re.I)


def _windows(text: str) -> list[str]:
    """Максимальные соседние предложения с исходными пробелами, без обрезки."""
    starts = [0, *(match.end() for match in _BOUNDARY.finditer(text)), len(text)]
    windows = []
    end = 0
    for index, start in enumerate(starts[:-1]):
        while end + 1 < len(starts) and starts[end + 1] - start <= 1600:
            end += 1
        if end > index and (not windows or end != windows[-1][0]):
            passage = text[start:starts[end]].strip()
            if passage and not _UNSAFE.search(passage):
                windows.append((end, passage))
        end = max(end, index + 1)
    return [passage for _, passage in windows]


def _quote(item: PatentResult, terms: set[str], vector: list[float], url: str) -> str:
    passages = _windows(item.abstract)
    if not passages:
        raise SemanticUnavailable("нет безопасного полного фрагмента")
    if len(passages) == 1:
        return passages[0]
    title = set(preprocess(item.title))

    def coverage(text: str) -> float:
        words = set(preprocess(text))
        return len(words & terms) / max(1, len(terms)) + 0.25 * len(title & words) / max(1, len(title))

    candidates = sorted(passages, key=coverage, reverse=True)[:6]
    vectors = _embeddings(url, candidates)
    scores = [_cosine(vector, other) + 0.2 * coverage(text)
              for text, other in zip(candidates, vectors, strict=True)]
    # При равных оценках предпочитаем больше разных слов вместо повторов.
    best = max(range(len(scores)), key=lambda i: (scores[i], len(set(candidates[i].split()))))
    return candidates[best]


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise SemanticUnavailable("размерность вектора изменилась")
    return _similarity(left, right)


def classify_verified(query: str, context: Sequence[PatentResult], base_url: str) -> CheckedAnswer:
    """Каждый кандидат проходит оба порога самостоятельно. Ответ строится без генерации."""
    if not context:
        return CheckedAnswer((), (), ())
    url = base_url.rstrip("/").removesuffix("/v1")
    if not is_loopback_url(url) or re.search(r"<\||<(?:Query|Document|Instruct)>", query, re.I):
        raise SemanticUnavailable("неподходящий адрес или управляющий маркер")
    texts = [f"{item.title}\n{item.abstract}" for item in context]
    if any(not item.abstract.strip() or not re.fullmatch(r"[A-Za-z0-9-]+", item.id)
           or _UNSAFE.search(text) for item, text in zip(context, texts, strict=True)):
        raise SemanticUnavailable("пустой реферат или небезопасная разметка")
    vector, *vectors = _embeddings(url, [INSTRUCTION + query, *texts])
    scores = [_cosine(vector, other) for other in vectors]
    cutoff = max(0.50, max(scores) - 0.10)
    terms = set(preprocess(query))
    paragraphs = []
    decisions = []
    with httpx.Client(base_url=url, timeout=45, trust_env=False) as client:
        for item, text, score in zip(context, texts, scores, strict=True):
            positive = score >= cutoff and _pair_score(client, query, text, ANALOG_TASK) >= -6
            if positive:
                quote = _quote(item, terms, vector, url)
                paragraphs.append(f"[{item.id}] Аналог. «{quote}»")
            else:
                paragraphs.append(f"[{item.id}] Не аналог.")
            decisions.append(positive)
    return CheckedAnswer(tuple(paragraphs), tuple(decisions), ())

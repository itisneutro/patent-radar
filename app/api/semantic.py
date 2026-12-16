"""Локальная семантическая проверка первых кандидатов BM25."""
import math
import re
from collections.abc import Sequence

import httpx

from app.api.answer import CheckedAnswer
from app.api.schemas import PatentResult
from app.llm.client import is_loopback_url
from app.search.preprocess import preprocess

MODEL = "qwen3-embedding:0.6b"
MIN_SIMILARITY = 0.52
MAX_GAP = 0.10
INSTRUCTION = (
    "Instruct: Retrieve patent abstracts describing an invention or technical method "
    "with the same primary purpose and application as the described idea.\nQuery: "
)


class SemanticUnavailable(Exception):
    """Модель сравнения не вернула пригодные векторы."""


def _embeddings(base_url: str, inputs: list[str]) -> list[list[float]]:
    url = base_url.rstrip("/").removesuffix("/v1")
    if not is_loopback_url(url):
        raise SemanticUnavailable("для семантического сравнения нужен локальный Ollama")
    try:
        with httpx.Client(timeout=35, trust_env=False) as client:
            response = client.post(
                url + "/api/embed", json={"model": MODEL, "input": inputs, "truncate": False}
            )
            response.raise_for_status()
            vectors = response.json()["embeddings"]
        if not isinstance(vectors, list) or len(vectors) != len(inputs):
            raise ValueError("неверное количество векторов")
        dimension = len(vectors[0])
        if not dimension or any(
            len(vector) != dimension or not all(math.isfinite(value) for value in vector)
            for vector in vectors
        ):
            raise ValueError("неверные компоненты векторов")
        return vectors
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as error:
        raise SemanticUnavailable("модель сравнения не вернула пригодные векторы") from error


def _similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _fragments(abstract: str) -> list[str]:
    """Делит длинный реферат на короткие дословные отрывки."""

    sentences = re.split(r"(?<=[.!?;])\s+(?=[А-Яа-яЁёA-Za-z])", " ".join(abstract.split()))
    fragments = []
    for sentence in sentences:
        while len(sentence) > 540:
            cut = sentence.rfind(" ", 300, 540)
            if cut < 0:
                cut = 540
            fragments.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        if sentence:
            fragments.append(sentence)
    return list(dict.fromkeys(fragments))


def classify_semantically(query: str, context: Sequence[PatentResult], base_url: str) -> CheckedAnswer:
    """Сравнивает рефераты с идеей и выбирает относящиеся к ней дословные фрагменты."""
    if not context:
        return CheckedAnswer((), (), ())
    query_vector, *vectors = _embeddings(
        base_url, [INSTRUCTION + query, *[f"{item.title}\n{item.abstract}" for item in context]]
    )
    similarities = [_similarity(query_vector, vector) for vector in vectors]
    threshold = max(MIN_SIMILARITY, max(similarities) - MAX_GAP)
    fragments = {
        index: _fragments(item.abstract)
        for index, item in enumerate(context)
        if similarities[index] >= threshold and item.abstract.strip()
    }
    inputs = [fragment for group in fragments.values() for fragment in group]
    fragment_vectors = iter(_embeddings(base_url, inputs) if inputs else [])
    paragraphs = []
    verdicts = []
    for index, item in enumerate(context):
        if index not in fragments:
            paragraphs.append(f"[{item.id}] Не аналог.")
            verdicts.append(False)
            continue
        texts = fragments[index]
        vectors = [next(fragment_vectors) for _ in texts]
        idea_terms = set(preprocess(query))
        lexical = [len(set(preprocess(text)) & idea_terms) for text in texts]
        scores = [
            _similarity(query_vector, vector) + 0.015 * overlap
            for vector, overlap in zip(vectors, lexical, strict=True)
        ]
        selected: list[int] = []
        available = set(range(len(texts)))
        for _ in range(min(3, len(texts))):
            def marginal_score(position: int) -> tuple[float, int]:
                redundancy = max(
                    (_similarity(vectors[position], vectors[prior]) for prior in selected),
                    default=0.0,
                )
                return scores[position] - 0.20 * redundancy, -position

            position = max(available, key=marginal_score)
            available.remove(position)
            if sum(len(texts[prior]) for prior in selected) + len(texts[position]) > 1200:
                continue
            selected.append(position)
        selected.sort()
        quotes = " ".join(f"«{texts[position]}»" for position in selected)
        paragraphs.append(f"[{item.id}] Аналог. {quotes}")
        verdicts.append(True)
    return CheckedAnswer(tuple(paragraphs), tuple(verdicts), ())

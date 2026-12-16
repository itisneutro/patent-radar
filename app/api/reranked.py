"""Парное сравнение кандидатов и подтверждающих фрагментов через локальный Ollama."""
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, tanh

import httpx

from app.api.answer import CheckedAnswer
from app.api.schemas import PatentResult
from app.api.semantic import INSTRUCTION, SemanticUnavailable, _embeddings, _fragments, _similarity
from app.llm.client import is_loopback_url

MODEL = "hf.co/QuantFactory/Qwen3-Reranker-0.6B-GGUF:Q8_0"
SYSTEM = "Decide whether the document satisfies the query under the given instruction. Answer only yes or no."
ANALOG_TASK = (
    "Find patent abstracts describing a technical solution with the same main purpose and object "
    "as the idea, including essential components. A shared technology or isolated keyword is insufficient."
)
EVIDENCE_TASK = (
    "Find a patent abstract passage with concrete technical details showing how the invention "
    "performs the main function requested in the query. A generic name or a shared topic is insufficient."
)


def _prompt(query: str, document: str, task: str) -> str:
    # Не даём данным образовать управляющие маркеры сырого шаблона.
    query = query.replace("<|", "＜|")
    document = document.replace("<|", "＜|")
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
        f"<Instruct>: {task}\n<Query>: {query}\n<Document>: {document}"
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _pair_score(client: httpx.Client, query: str, document: str, task: str) -> float:
    try:
        response = client.post("/api/generate", json={
            "model": MODEL, "prompt": _prompt(query, document, task), "raw": True, "stream": False,
            "logprobs": True, "top_logprobs": 15,
            "options": {"temperature": 0, "num_predict": 1, "num_ctx": 4096},
        })
        response.raise_for_status()
        result = response.json()
        scores = {
            entry["token"].strip().lower(): float(entry["logprob"])
            for entry in result["logprobs"][0]["top_logprobs"]
            if entry["token"].strip().lower() in {"yes", "no"}
        }
        if not scores or not all(isfinite(value) for value in scores.values()):
            raise ValueError("нет оценок ответов модели")
        return scores.get("yes", -22.0) - scores.get("no", -22.0)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        raise SemanticUnavailable("парная модель не вернула пригодную оценку") from error


def _select_quotes(
    client: httpx.Client, pool: ThreadPoolExecutor, query: str, texts: list[str], similarities: list[float],
) -> str:
    candidates = sorted(range(len(texts)), key=lambda index: (-similarities[index], index))[:12]
    paired = list(pool.map(lambda index: _pair_score(client, query, texts[index], EVIDENCE_TASK), candidates))
    ranked = sorted(
        zip(candidates, paired), key=lambda item: -(similarities[item[0]] + 0.30 * tanh(item[1] / 3))
    )
    selected: list[int] = []
    remaining = 1200
    for index, _ in ranked:
        if len(texts[index]) <= remaining:
            selected.append(index)
            remaining -= len(texts[index])
        if len(selected) == 3:
            break
    return " ".join(f"«{texts[index]}»" for index in sorted(selected))


def classify_with_reranker(query: str, context: Sequence[PatentResult], base_url: str) -> CheckedAnswer:
    """Сохраняет порядок выдачи BM25, проверяет назначение и извлекает точные цитаты."""
    if not context:
        return CheckedAnswer((), (), ())
    url = base_url.rstrip("/").removesuffix("/v1")
    if not is_loopback_url(url):
        raise SemanticUnavailable("для парного сравнения нужен локальный Ollama")
    documents = [f"{item.title}\n{item.abstract}" for item in context]
    vector, *embeddings = _embeddings(base_url, [INSTRUCTION + query, *documents])
    with httpx.Client(base_url=url, timeout=45, trust_env=False) as client, ThreadPoolExecutor(max_workers=2) as pool:
        scores = [_similarity(vector, embedding) for embedding in embeddings]
        cutoff = max(0.52, max(scores) - 0.10)
        excerpts = {
            index: _fragments(item.abstract)
            for index, item in enumerate(context) if scores[index] >= cutoff and item.abstract.strip()
        }
        if excerpts:
            paired = pool.map(lambda index: _pair_score(client, query, documents[index], ANALOG_TASK), excerpts)
            if max(paired) < -6:
                excerpts.clear()
        inputs = [text for passages in excerpts.values() for text in passages]
        passage_vectors = iter(_embeddings(base_url, inputs) if inputs else [])
        results = []
        verdicts = []
        for index, item in enumerate(context):
            passages = excerpts.get(index)
            if passages:
                similarities = [_similarity(vector, next(passage_vectors)) for _ in passages]
                quotes = _select_quotes(client, pool, query, passages, similarities)
                results.append(f"[{item.id}] Аналог. {quotes}")
                verdicts.append(True)
            else:
                results.append(f"[{item.id}] Не аналог.")
                verdicts.append(False)
    return CheckedAnswer(tuple(results), tuple(verdicts), ())

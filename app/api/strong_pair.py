"""Локальная парная проверка в сыром шаблоне Qwen3."""
import math
import httpx
from app.api.reranked import _prompt, ANALOG_TASK
from app.api.semantic import SemanticUnavailable

STRONG = "hf.co/QuantFactory/Qwen3-Reranker-4B-GGUF:Q5_K_M"


def margin(data: dict) -> float:
    try:
        top = data["logprobs"][0]["top_logprobs"]
        scores = {x["token"]: float(x["logprob"]) for x in top}
        choice = data["response"].strip().lower()
        if choice not in ("yes", "no") or choice not in scores:
            raise ValueError
        if not all(math.isfinite(x) and x <= 0.0001 for x in scores.values()):
            raise ValueError
        # Если один класс отсутствует в top-k, возвращаем консервативную границу.
        bound = min(scores.values())
        if len(scores) < 2:
            raise ValueError
        result = scores.get("yes", bound) - scores.get("no", bound)
        if (choice == "yes" and result < 0) or (choice == "no" and result > 0):
            raise ValueError
        return result
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise SemanticUnavailable("некорректный ответ парной модели") from exc


def pair(client: httpx.Client, query: str, document: str, model: str = STRONG,
         task: str = ANALOG_TASK, trace: dict | None = None) -> float:
    response = client.post("/api/generate", json={
        "model": model, "prompt": _prompt(query, document, task), "raw": True,
        "stream": False, "logprobs": True, "top_logprobs": 20,
        "options": {"temperature": 0, "seed": 42, "num_predict": 1, "num_ctx": 4096},
    })
    response.raise_for_status()
    data = response.json()
    if trace is not None:
        trace.update({k: data.get(k) for k in ("response", "model", "logprobs", "total_duration", "prompt_eval_count")})
    return margin(data)

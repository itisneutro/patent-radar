"""V4. Проверка трудных пар и подбор связного доказательства."""
import re

from app.api.multiview import MultiPipeline, terms, unmet
from app.api.relations import conflict, evidence
from app.api.reranked import MODEL
from app.api.semantic import SemanticUnavailable
from app.api.strong_pair import pair
from app.api.vector_store import DiskIndex
from app.api.verified import _windows


def constraints(query: str) -> str:
    """Снять ложный ограничитель в присоединительной конструкции."""
    return re.sub(r"\bне\s+только\b", "", query, flags=re.I)


def connected(text: str, title: str, query: str, rewrite: str) -> str:
    """Сохранить соседние предложения, в которых может быть указана роль узла."""
    windows = _windows(text)
    if not windows:
        raise SemanticUnavailable("нет связного основания")
    original, extra, topic = map(terms, (query, rewrite, title))

    def coverage(span: str) -> int:
        found = terms(span)
        return 3 * len(found & original) + len(found & extra) + len(found & topic)

    best = max(windows, key=coverage)
    if not coverage(best):
        raise SemanticUnavailable("нет опоры в выбранном фрагменте")
    return best


class BalancedPipeline(MultiPipeline):
    threshold = -3.5
    intro = (
        "Языковая модель сопоставила назначение и устройство решений с вашей идеей. "
        "У каждого выбранного аналога приведён связный фрагмент его реферата. "
        "Сходство по основной функции не гарантирует совпадения всех деталей."
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index = DiskIndex()

    def missing(self, query, text):
        return unmet(constraints(query), text)

    def check_pair(self, client, query, doc, trace):
        if conflict(query, doc):
            return None
        small = pair(client, query, doc, MODEL)
        strong = pair(client, query, doc) if small < -2 else None
        trace.setdefault("cascade", []).append((small, strong))
        return small if strong is None else 0.75 * strong + 0.25 * small

    def select(self, item, query, rewrite, trace):
        span = connected(item.abstract, item.title, query, rewrite)
        if self.missing(query, item.title + " " + span):
            raise SemanticUnavailable("нет опоры обязательного ограничения")
        claims = evidence(query, item.abstract, [span])
        if any(c["support"] == "contradicted" for c in claims):
            raise SemanticUnavailable("противоречие в опоре")
        trace.setdefault("claims", {})[item.id] = claims
        return [span]

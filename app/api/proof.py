"""Экспериментальный режим Z. Ранжирование P и проверка свидетельств по исходному тексту."""
from app.api.multiview import MultiPipeline, unmet
from app.api.reranked import MODEL
from app.api.relations import conflict, recover, evidence
from app.api.semantic import SemanticUnavailable
from app.api.strong_pair import pair
from app.api.vector_store import DiskIndex


class ProofPipeline(MultiPipeline):
    threshold = -2.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.index = DiskIndex()

    def check_pair(self, client, query, doc, trace):
        if conflict(query, doc):
            return None
        initial = pair(client, query, doc, MODEL)
        final = pair(client, query, doc) if initial < -2 else initial
        trace.setdefault("cascade", []).append((initial, final))
        return final

    def select(self, item, query, rewrite, trace):
        parts = recover(item.abstract, item.title, query, rewrite)
        if not parts or unmet(query, item.title + " " + " ".join(parts)):
            raise SemanticUnavailable("нет подтверждения обязательного признака")
        audit = evidence(query, item.abstract, parts)
        if any(c["support"] == "contradicted" for c in audit):
            raise SemanticUnavailable("противоречие в опоре")
        trace.setdefault("claims", {})[item.id] = audit
        return parts

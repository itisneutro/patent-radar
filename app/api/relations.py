"""Морфологические признаки и поиск связанного основания в реферате."""
from dataclasses import dataclass
import re
from app.search.preprocess import _analyzer
from app.api.multiview import CONTROL, STRICT, NEG, terms, fragments

ACTION = {"VERB", "INFN", "GRND", "PRTF", "PRTS"}
FUNCTION = re.compile(r"для |с помощью |посредством |обеспеч|позволя|в результате|при этом|за сч[её]т", re.I)


@dataclass(frozen=True)
class Relation:
    source: str
    start: int
    end: int
    subject: str
    action: str
    target: str
    means: str
    result: str
    conditions: tuple[str, ...]
    negative: tuple[str, ...]
    mandatory: bool
    optional: bool


def analyze(text: str) -> list[Relation]:
    """Храним исходные границы. Неизвестные роли остаются пустыми."""
    result = []
    for part in re.finditer(r"[^.!?;:\n]+", text):
        s = part[0]
        words = [(m[0], _analyzer().parse(m[0].lower())[0].tag) for m in re.finditer(r"[а-яё-]+", s, re.I)]
        j = next((i for i, (_, t) in enumerate(words) if t.POS in ACTION), len(words))
        subject = next((w for w, t in reversed(words[:j]) if t.POS == "NOUN" and t.case == "nomn"), "")
        action = words[j][0] if j < len(words) else ""
        target = next((w for w, t in words[j+1:] if t.POS == "NOUN" and t.case in {"accs","gent","nomn"}), "")
        means = next((w for w, t in words[j+1:] if t.POS == "NOUN" and t.case == "ablt"), "")
        tool = re.search(r"(?i)(?:посредством|с помощью|за сч[её]т) ([^,]+)", s)
        end = re.search(r"(?i)(?:чтобы|для|в результате) ([^,]+)", s)
        conditions = tuple(re.findall(r"(?i)\b(?:при|после|перед|когда|если|внутри|над|под|между) [^,]+|автоматически|вручную", s))
        result.append(Relation(s, part.start(), part.end(), subject, action, target,
                               tool[1] if tool else means, end[1] if end else "", conditions,
                               tuple(NEG.findall(s)), bool(STRICT.search(s)),
                               bool(re.search(r"желательно|например|можно", s, re.I))))
    return result


def conflict(query: str, text: str) -> bool:
    """Узкие явные противоречия без вывода от отсутствия сведений."""
    if re.search(r"автоматически", query, re.I) and re.search(r"только вручную", text, re.I):
        return True
    for word in re.findall(r"(?i)\bбез ([а-яё-]+)", query):
        if any(terms(word) & terms(m) for m in re.findall(r"(?i)(?:с помощью|посредством) ([а-яё-]+)", text)):
            return True
    return False


def recover(text: str, title: str, query: str, rewrite: str, mode: str = "repair") -> list[str]:
    """Сначала ищем один фрагмент, затем дополняем недостающую связь по всему тексту."""
    concepts = terms(query)
    topic = terms(title)
    roles = analyze(query)
    groups = [terms(v) for r in roles for v in (r.action, r.target, r.means, r.result, *r.conditions) if v]
    groups = [g for g in groups if g]
    extra = terms(rewrite)
    parts = [(j, text[a:b].strip()) for j, (a, b) in enumerate(fragments(text))]
    parts = [(j,s) for j,s in parts if 24 <= len(s) <= 1650 and not CONTROL.search(s)]
    if not parts:
        return []
    tokens = {j: terms(s) for j,s in parts}
    def weight(words):
        return (3*len(words & concepts) + 1.2*len(words & extra) + len(words & topic)
                + 2*sum(bool(words & g) for g in groups))
    def merit(pair):
        j,s = pair
        score = weight(tokens[j]) + min(2, len(s)/170) + bool(FUNCTION.search(s))
        if "относится к" in s.lower() and len(s)<170:
            score -= 2
        return score
    first = max(parts,key=merit)
    center = first[0]
    if mode != "repair":
        offsets = {"one": [0], "before":[-1,0], "after":[0,1], "three":[-1,0,1]}[mode]
        return [s for j,s in parts if j-center in offsets]
    chosen = [first]
    covered = tokens[center]
    budget = 1650-len(first[1])
    while len(chosen)<4:
        pool = [(j,s) for j,s in parts if len(s)<=budget and s not in {v for _,v in chosen}]
        if not pool:
            break
        def gain(pair):
            j,s = pair
            bonus = 1.5 if any(abs(j-k)==1 for k,_ in chosen) else 0
            return weight(covered | tokens[j])-weight(covered)+bonus+bool(FUNCTION.search(s))+min(1,len(s)/300)
        candidate = max(pool,key=gain)
        if gain(candidate)<2.1:
            break
        j,s = candidate
        chosen.append(candidate)
        covered = covered | tokens[j]
        budget -= len(s)
    if not covered & (topic | concepts | extra):
        return []
    return [s for j,s in sorted(chosen)]


def evidence(query: str, abstract: str, quotes: list[str]) -> list[dict]:
    """Проверка точного источника и совместной опоры ролей в одном предложении."""
    if not quotes or any(not s or s not in abstract for s in quotes):
        raise ValueError("нет опоры в реферате")
    claims = []
    for r in analyze(query):
        groups = [terms(v) for v in (r.subject, r.action, r.target, r.means, r.result) if terms(v)]
        def hits(s):
            words = terms(s)
            return sum(bool(g & words) for g in groups)
        source = max(quotes,key=hits)
        n = hits(source)
        state = "supported" if groups and n==len(groups) else "partial" if n else "absent"
        if conflict(r.source, source):
            state = "contradicted"
        claims.append(dict(feature=r.source, claim=[r.subject,r.action,r.target,r.means,r.result],
                           source_span=source if n else "", support=state, confidence=n/max(1,len(groups))))
    return claims

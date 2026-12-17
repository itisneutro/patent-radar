"""Повтор контроля W или пересчёт сохранённого прогона без вызова моделей."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def measure(mode, questions, path):
    import sys
    sys.path.insert(0, str(ROOT))
    from app.api.balanced import BalancedPipeline
    from app.api.grounded_rag import RagPipeline
    from app.api.schemas import SearchRequest

    pipe = (RagPipeline if mode == "V5" else BalancedPipeline).from_corpus()
    with path.open("x", encoding="utf-8") as stream:
        for question in questions:
            query = question["query"]
            result = pipe.run(SearchRequest(query=query, top_k=10))
            row = dict(query=query, status=result.status, answer=result.response.answer,
                       ranking=[item.id for item in result.response.results])
            print(json.dumps({"id": question["id"], mode: row}, ensure_ascii=False),
                  file=stream, flush=True)


def score(mode, questions, rows):
    corpus = {x["id"]: x["abstract"] for x in read(ROOT / "data/corpus/patents.jsonl")}
    answers = {x["id"]: x[mode] for x in rows}
    if set(answers) != {q["id"] for q in questions} or len(rows) != len(questions):
        raise ValueError("Неполный контроль или повтор номера")
    normal, traps = [], []
    for q in questions:
        item = answers[q["id"]]
        ids, text = item["ranking"], item["answer"]
        if item["query"] != q["query"] or len(ids) != len(set(ids)) or not set(ids) <= corpus.keys():
            raise ValueError(q["id"])
        gold = set(q["relevant"])
        if not gold:
            traps.append(item["status"] in {"no_results", "no_analogs"})
            continue
        top = ids[:5]
        pairs = re.findall(r"(?m)^\[([^\]]+)\] Аналог\. [^«\n]*«(.*)»$", text)
        valid = re.findall(r"\[([^\]]+)\]", text) == top
        valid &= all(span and span in corpus[i] and all(re.search(p, span, re.I)
                     for p in q["pattern"].split(";")) for i, span in pairs)
        chosen = {i for i, _ in pairs}
        valid &= all(f"[{i}] Не аналог." in text for i in set(top) - chosen)
        valid &= len(pairs) == len(chosen) and bool(chosen) and chosen == gold.intersection(top)
        valid &= item["status"] == "explained"
        normal.append(dict(Accuracy=int(valid), Recall5=len(gold.intersection(top)) / len(gold),
                           Recall10=len(gold.intersection(ids[:10])) / len(gold),
                           MRR10=next((1 / n for n, i in enumerate(ids[:10], 1) if i in gold), 0)))
    return dict(n=len(normal), traps=len(traps), CRR=mean(traps),
                **{k: round(mean(row[k] for row in normal), 5) for k in normal[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["V4", "V5"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--run", action="store_true", help="вызвать Ollama, создать новый файл")
    args = parser.parse_args()
    reference = read(HERE / "questions.jsonl")
    if args.run:
        measure(args.mode, reference, args.path)
    print(score(args.mode, reference, read(args.path)))

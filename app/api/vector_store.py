"""Локальный снимок только векторов корпуса. Запросы в файл не попадают."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections.abc import Mapping

import httpx

from app.api.multiview import Index, LARGE, MODEL, VERSION, INSTRUCTION, SELECTED_CONFIG, embed
from app.api.semantic import SemanticUnavailable

DIMENSIONS = {LARGE: 2560, MODEL: 1024}
FORMAT = 1


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(vectors, records) -> bool:
    if not isinstance(vectors, dict) or set(vectors) != set(DIMENSIONS):
        return False
    for name, size in DIMENSIONS.items():
        data = vectors[name]
        if not isinstance(data, dict) or set(data) != set(records):
            return False
        for row in data.values():
            if not isinstance(row, list) or len(row) != size:
                return False
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in row):
                return False
            if not 0.98 < sum(x*x for x in row) < 1.02:
                return False
    return True


class DiskIndex(Index):
    def __init__(self, directory: Path | None = None):
        super().__init__()
        self.directory = directory or Path.home() / ".cache" / "patent-radar"
        self.origin = "empty"

    def read(self, key: str, records):
        path = self.directory / "vectors.json"
        try:
            if path.stat().st_size > 64 * 1024**2:
                return None
            obj = json.loads(path.read_bytes())
            if obj["key"] == key and validate(obj["data"], records) and obj["sha"] == digest([key, obj["data"]]):
                return obj["data"]
        except (OSError, KeyError, ValueError, TypeError, RecursionError, OverflowError):
            pass
        return None

    def write(self, key: str, data):
        tmp = None
        try:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, mode="w", delete=False) as f:
                tmp = Path(f.name)
                json.dump(dict(key=key, data=data, sha=digest([key, data])), f, allow_nan=False)
            tmp.replace(self.directory / "vectors.json")
        except OSError:
            if tmp:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    def get(self, client: httpx.Client, records: Mapping):
        with self.lock:
            r = client.get("/api/tags", timeout=5)
            r.raise_for_status()
            tags = {m["name"]: m["digest"] for m in r.json()["models"]}
            models = {n: tags[n] for n in DIMENSIONS}
            if not all(models.values()):
                raise SemanticUnavailable("неизвестная версия модели")
            key = digest([FORMAT, str(client.base_url), models, DIMENSIONS, VERSION,
                          repr(SELECTED_CONFIG), INSTRUCTION, "title LF abstract ctx4096 v1", records])
            if self.snapshot and self.snapshot[0] == key:
                self.origin = "ram"
                return self.snapshot[1]
            vectors = self.read(key, records)
            self.origin = "disk"
            if vectors is None:
                texts = [f"{d['title']}\n{d['abstract']}" for d in records.values()]
                vectors = {m: dict(zip(records, embed(client, m, texts), strict=True)) for m in models}
                if not validate(vectors, records):
                    raise SemanticUnavailable("размер или состав векторов изменился")
                self.write(key, vectors)
                self.origin = "build"
            self.snapshot = key, vectors
            return vectors

"""读写 JSONL / YAML 的小工具。"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from broker_rl.sim.types import Task


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_tasks(path: str | Path, limit: int | None = None) -> list[Task]:
    return [Task.from_dict(row) for row in read_jsonl(path, limit)]


def load_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 的顶层必须是映射")
    return data


class MetricLogger:
    """每条指标同时打印到终端并追加到 JSONL，训练中断后曲线不丢。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self.start = time.time()

    def log(self, record: dict[str, Any]) -> None:
        record = {**record, "elapsed_s": round(time.time() - self.start, 1)}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        parts = [f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}" for key, value in record.items()]
        print("  ".join(parts), flush=True)

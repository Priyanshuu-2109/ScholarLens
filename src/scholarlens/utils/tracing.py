"""Lightweight JSON run tracing (LangSmith-like spans written as JSONL).

Every agent run produces one ``Trace`` with a span per node: name, latency, tokens,
retrieved ids and arbitrary metadata. Traces are appended to
``<traces_dir>/YYYY-MM-DD.jsonl`` and also returned in API responses.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scholarlens.utils import metrics


@dataclass
class Span:
    node: str
    start: float
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved_ids: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def add_tokens(self, prompt: int, completion: int) -> None:
        self.prompt_tokens += prompt
        self.completion_tokens += completion


@dataclass
class Trace:
    query: str
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, node: str, **meta: Any) -> Iterator[Span]:
        s = Span(node=node, start=time.perf_counter(), meta=dict(meta))
        try:
            yield s
        except Exception as e:
            s.error = repr(e)
            raise
        finally:
            s.latency_ms = round((time.perf_counter() - s.start) * 1000, 1)
            self.spans.append(s)
            metrics.NODE_LATENCY.labels(node=node).observe(s.latency_ms / 1000)
            if s.prompt_tokens or s.completion_tokens:
                metrics.LLM_TOKENS.labels(node=node, kind="prompt").inc(s.prompt_tokens)
                metrics.LLM_TOKENS.labels(node=node, kind="completion").inc(s.completion_tokens)

    def to_dict(self) -> dict[str, Any]:
        spans = [{k: v for k, v in asdict(s).items() if k != "start"} for s in self.spans]
        return {
            "run_id": self.run_id,
            "query": self.query,
            "started_at": self.started_at,
            "total_latency_ms": round(sum(s["latency_ms"] for s in spans), 1),
            "total_tokens": sum(s["prompt_tokens"] + s["completion_tokens"] for s in spans),
            "spans": spans,
        }

    def write(self, traces_dir: Path) -> Path:
        traces_dir.mkdir(parents=True, exist_ok=True)
        path = traces_dir / f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(self.to_dict(), default=str) + "\n")
        return path

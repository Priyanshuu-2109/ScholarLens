"""Prometheus metrics shared across the agent and API."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160)

NODE_LATENCY = Histogram(
    "scholarlens_node_latency_seconds", "Latency per agent node", ["node"], buckets=_BUCKETS
)
REQUEST_LATENCY = Histogram(
    "scholarlens_request_latency_seconds", "End-to-end /ask latency", buckets=_BUCKETS
)
REQUESTS = Counter("scholarlens_requests_total", "Questions answered", ["route"])
RETRIEVAL_HITS = Counter(
    "scholarlens_retrieval_hits_total", "Contexts returned by retrieval per modality", ["modality"]
)
VERIFIER_RETRIES = Counter("scholarlens_verifier_retries_total", "Verifier-triggered retries")
ABSTENTIONS = Counter("scholarlens_abstentions_total", "Abstained answers", ["reason"])
LLM_TOKENS = Counter("scholarlens_llm_tokens_total", "LLM tokens", ["node", "kind"])

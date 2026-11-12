"""RAGAS-style generation metrics computed with an LLM judge.

We re-implement the RAGAS metric *definitions* (Es et al., 2023) instead of calling the `ragas`
package: its prompts expect strong hosted judges and its output parsing fails frequently with a
local 7B model. Every metric uses one batched JSON call per question so a full run stays tractable
on a laptop. Definitions:

* faithfulness      = supported answer statements / answer statements (vs. retrieved contexts)
* answer_relevancy  = mean cosine(question, q'_i) over 3 questions q'_i generated from the answer
* context_precision = mean over relevant positions k of precision@k (RAGAS average precision),
                      relevance of each retrieved context judged w.r.t. the gold answer
* context_recall    = gold-answer statements attributable to the retrieved contexts / statements
* answer_correctness (extra) = judge score in {0, 0.5, 1} comparing answer to the gold answer
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from pydantic import BaseModel

from scholarlens.agent.citations import strip_citations
from scholarlens.llm import LLMClient
from scholarlens.utils import get_logger

log = get_logger(__name__)


class _Verdicts(BaseModel):
    verdicts: list[bool]


class _Questions(BaseModel):
    questions: list[str]


class _Correctness(BaseModel):
    score: float
    reason: str = ""


def _statements(text: str) -> list[str]:
    text = strip_citations(text)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) >= 4]
    return sents[:12]


def _ctx_block(contexts: list[str], max_words: int = 220) -> str:
    return "\n\n".join(f"[{i}] " + " ".join(c.split()[:max_words]) for i, c in enumerate(contexts, 1))


class Judge:
    def __init__(self, llm: LLMClient, embed: Any = None) -> None:
        self.llm = llm
        self.embed = embed  # TextEncoder for answer relevancy
        self.tokens = 0

    def _verdicts(self, system: str, user: str, n: int) -> list[bool] | None:
        try:
            out, resp = self.llm.chat_json(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                _Verdicts,
                max_tokens=40 + 8 * n,
            )
            self.tokens += resp.prompt_tokens + resp.completion_tokens
            v = out.verdicts
            return (v + [False] * n)[:n]
        except Exception as e:
            log.warning("judge failed: %s", e)
            return None

    def faithfulness(self, answer: str, contexts: list[str]) -> float | None:
        stmts = _statements(answer)
        if not stmts or not contexts:
            return None
        sys = (
            "Judge whether each statement is supported by the context passages (directly stated or clearly "
            'implied; numbers must match). Return JSON {"verdicts": [true/false per statement]}.'
        )
        user = f"Context:\n{_ctx_block(contexts)}\n\nStatements:\n" + "\n".join(
            f"{i}. {s}" for i, s in enumerate(stmts, 1)
        )
        v = self._verdicts(sys, user, len(stmts))
        return None if v is None else sum(v) / len(v)

    def context_recall(self, gold: str, contexts: list[str]) -> float | None:
        stmts = _statements(gold) or [gold]
        if not contexts:
            return 0.0
        sys = (
            "For each statement from a reference answer, decide if it can be attributed to the context passages. "
            'Return JSON {"verdicts": [true/false per statement]}.'
        )
        user = f"Context:\n{_ctx_block(contexts)}\n\nStatements:\n" + "\n".join(
            f"{i}. {s}" for i, s in enumerate(stmts, 1)
        )
        v = self._verdicts(sys, user, len(stmts))
        return None if v is None else sum(v) / len(v)

    def context_precision(self, question: str, gold: str, contexts: list[str]) -> float | None:
        if not contexts:
            return 0.0
        sys = (
            "For each numbered context passage, decide whether it is useful for arriving at the reference answer "
            'to the question. Return JSON {"verdicts": [true/false per passage, in order]}.'
        )
        user = f"Question: {question}\nReference answer: {gold}\n\nPassages:\n{_ctx_block(contexts, 160)}"
        v = self._verdicts(sys, user, len(contexts))
        if v is None:
            return None
        if not any(v):
            return 0.0
        precs = [sum(v[: k + 1]) / (k + 1) for k in range(len(v)) if v[k]]
        return float(np.mean(precs))

    def answer_relevancy(self, question: str, answer: str, n: int = 3) -> float | None:
        if self.embed is None or not answer.strip():
            return None
        try:
            out, resp = self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": f'Write {n} different questions that the given answer would answer. Return JSON {{"questions": [...]}}.',
                    },
                    {"role": "user", "content": strip_citations(answer)},
                ],
                _Questions,
                max_tokens=160,
            )
            self.tokens += resp.prompt_tokens + resp.completion_tokens
            qs = [q for q in out.questions if q.strip()][:n]
            if not qs:
                return None
            vecs = self.embed.encode_docs([question, *qs])
            return float(np.mean(vecs[1:] @ vecs[0]))
        except Exception as e:
            log.warning("answer relevancy failed: %s", e)
            return None

    def correctness(self, question: str, gold: str, answer: str) -> float | None:
        sys = (
            "Grade a predicted answer against a reference answer to a question about research papers. "
            "score=1 if it contains the key facts of the reference (numbers must match) without contradicting it, "
            "0.5 if partially correct or missing a key fact, 0 if wrong, contradictory or an abstention. "
            'Return JSON {"score": 0|0.5|1, "reason": "<15 words"}.'
        )
        try:
            out, resp = self.llm.chat_json(
                [
                    {"role": "system", "content": sys},
                    {
                        "role": "user",
                        "content": f"Question: {question}\nReference: {gold}\nPrediction: {strip_citations(answer)}",
                    },
                ],
                _Correctness,
                max_tokens=60,
            )
            self.tokens += resp.prompt_tokens + resp.completion_tokens
            return min(1.0, max(0.0, round(out.score * 2) / 2))
        except Exception as e:
            log.warning("correctness failed: %s", e)
            return None

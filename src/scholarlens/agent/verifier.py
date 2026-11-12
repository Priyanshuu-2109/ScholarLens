"""Claim-level faithfulness verification.

Each answer sentence is a claim; it is checked against the units it cites:
* ``nli``    - cross-encoder NLI (DeBERTa-v3) entailment probability, max over sliding windows of
               each cited passage;
* ``llm``    - batched LLM judge over (claim, cited evidence);
* ``hybrid`` - NLI first, then the LLM judge only for claims NLI rejects that cite a table or
               figure (NLI models are weak on markdown tables / numeric lookups).
Faithfulness = supported claims / claims. Citation accuracy = supporting citations / citations.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from scholarlens.agent.citations import resolve_all, split_claims, strip_citations
from scholarlens.agent.prompts import JUDGE_SYSTEM
from scholarlens.agent.schemas import ClaimCheck, JudgeVerdicts, Verification
from scholarlens.config import Settings
from scholarlens.ingest.schema import Unit
from scholarlens.llm import LLMClient
from scholarlens.utils import get_logger, pick_device

log = get_logger(__name__)
_lock = threading.Lock()
_nli: dict[str, Any] = {}


def _unit_evidence(u: Unit) -> str:
    if u.modality == "table":
        return f"{u.caption}\n{u.description}\n{u.markdown[:2500]}"
    if u.modality == "figure":
        return f"{u.caption}\n{u.description}"
    return u.text


class NLIScorer:
    def __init__(self, model_name: str, device: str = "auto") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=pick_device(device), max_length=512)
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.entail_idx = next(i for i, lab in id2label.items() if "entail" in lab)

    def entailment(self, premises: list[str], hypothesis: str) -> np.ndarray:
        if not premises:
            return np.zeros(0)
        logits = np.asarray(self.model.predict([(p, hypothesis) for p in premises], batch_size=16))
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return probs[:, self.entail_idx]  # type: ignore[no-any-return]


def get_nli(s: Settings) -> NLIScorer:
    with _lock:
        if s.models.nli not in _nli:
            _nli[s.models.nli] = NLIScorer(s.models.nli, s.models.device)
        return _nli[s.models.nli]  # type: ignore[no-any-return]


def _windows(text: str, size: int = 180, stride: int = 120) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    return [" ".join(words[i : i + size]) for i in range(0, max(1, len(words) - size + stride), stride)]


class Verifier:
    def __init__(
        self,
        s: Settings,
        llm: LLMClient | None = None,
        mode: str | None = None,
        aliases: dict[str, list[str]] | None = None,
    ) -> None:
        self.s = s
        self.llm = llm
        self.mode = mode or s.agent.verifier
        self.threshold = s.agent.nli_entail_threshold
        self.aliases = aliases or {}

    def _premise_prefix(self, unit: Unit) -> str:
        """Name the source paper in the premise.

        Answers say "the DDPM paper reports X" while passages say "we obtain X"; without the paper's
        identity in the premise, NLI scores such true claims ~0 (measured: 0.000 -> 0.998).
        """
        short = [a for a in self.aliases.get(unit.paper_id, []) if a != unit.title and len(a.split()) <= 3][
            :4
        ]
        aka = f" ({', '.join(short)})" if short else ""
        return f"This is from the paper '{unit.title}'{aka}. In this paper, the authors write: "

    def _nli_score(self, claim: str, unit: Unit) -> float:
        nli = get_nli(self.s)
        prefix = self._premise_prefix(unit)
        return float(nli.entailment([prefix + w for w in _windows(_unit_evidence(unit))], claim).max())

    def _judge(self, items: list[tuple[str, list[Unit]]]) -> tuple[list[bool], tuple[int, int]]:
        assert self.llm is not None
        blocks = []
        for i, (claim, units) in enumerate(items, 1):
            ev = "\n".join(f"- {u.citation()} {' '.join(_unit_evidence(u).split()[:220])}" for u in units)
            blocks.append(f"Claim {i}: {claim}\nEvidence:\n{ev}")
        msgs = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": "\n\n".join(blocks)}]
        try:
            out, resp = self.llm.chat_json(msgs, JudgeVerdicts, max_tokens=120)
            verdicts = (out.verdicts + [False] * len(items))[: len(items)]
            return verdicts, (resp.prompt_tokens, resp.completion_tokens)
        except Exception as e:
            log.warning("LLM judge failed: %s", e)
            return [False] * len(items), (0, 0)

    def verify(self, answer: str, units: list[Unit]) -> tuple[Verification, tuple[int, int]]:
        """Check each cited claim; returns the verification and LLM-judge token usage."""
        tokens = (0, 0)
        checks: list[ClaimCheck] = []
        cites_ok: list[int] = []  # supporting citations per claim
        pending: list[tuple[int, str, list[Unit]]] = []  # claims sent to the LLM judge
        for cl in split_claims(answer):
            hyp, cites = strip_citations(cl.text), cl.citations
            per_cite = [resolve_all(c, units) for c in cites]
            resolved = list({u.id: u for us in per_cite for u in us}.values())
            check = ClaimCheck(
                claim=hyp,
                citations=[c.tag() for c in cites],
                unit_ids=[u.id for u in resolved],
                supported=False,
                score=0.0,
                method=self.mode,
            )
            check.inherited = cl.inherited
            checks.append(check)
            cites_ok.append(0)
            if not resolved:
                continue
            if self.mode == "llm":
                pending.append((len(checks) - 1, hyp, resolved))
                continue
            unit_score = {u.id: self._nli_score(hyp, u) for u in resolved}
            check.score = round(max(unit_score.values()), 3)
            check.supported = check.score >= self.threshold
            check.method = "nli"
            # a citation is correct if any unit it refers to entails the claim
            cites_ok[-1] = sum(any(unit_score[u.id] >= self.threshold for u in us) for us in per_cite)
            if not check.supported and self.mode == "hybrid" and any(u.modality != "text" for u in resolved):
                pending.append((len(checks) - 1, hyp, resolved))
        if pending and self.llm is not None:
            verdicts, tokens = self._judge([(h, us) for _, h, us in pending])
            for (idx, _h, _us), ok in zip(pending, verdicts, strict=True):
                checks[idx].method = "llm" if self.mode == "llm" else "nli+llm"
                if ok:
                    checks[idx].supported = True
                    checks[idx].score = 1.0
                    cites_ok[idx] = len(checks[idx].citations)  # judge saw all cited evidence jointly
        n = len(checks)
        # citation accuracy only over explicit (non-inherited) citations
        explicit = [i for i, c in enumerate(checks) if not c.inherited]
        n_cites = sum(len(checks[i].citations) for i in explicit)
        cites_ok = [cites_ok[i] for i in explicit]
        return (
            Verification(
                faithfulness=round(sum(c.supported for c in checks) / n, 3) if n else 0.0,
                citation_accuracy=round(sum(cites_ok) / n_cites, 3) if n_cites else 0.0,
                n_claims=n,
                claims=checks,
            ),
            tokens,
        )

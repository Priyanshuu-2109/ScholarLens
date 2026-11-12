"""Structured outputs exchanged between agent nodes (validated with Pydantic)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

QueryType = Literal[
    "factual_text", "figure_question", "table_lookup", "comparison_multi_paper", "out_of_scope"
]
ModalityName = Literal["text", "figure", "table"]

DEFAULT_MODALITIES: dict[str, list[str]] = {
    "factual_text": ["text", "table", "figure"],
    "figure_question": ["figure", "text"],
    "table_lookup": ["table", "text"],
    "comparison_multi_paper": ["text", "table", "figure"],
    "out_of_scope": [],
}


class RouteDecision(BaseModel):
    query_type: QueryType
    modalities: list[ModalityName] = Field(default_factory=list)
    needs_decomposition: bool = False
    reason: str = ""

    @field_validator("modalities", mode="before")
    @classmethod
    def _lower(cls, v: object) -> object:
        if isinstance(v, list):
            mapping = {"figures": "figure", "tables": "table", "image": "figure", "images": "figure"}
            return [mapping.get(str(x).lower(), str(x).lower()) for x in v]
        return v

    def effective_modalities(self) -> list[str]:
        mods = list(dict.fromkeys(self.modalities or DEFAULT_MODALITIES[self.query_type]))
        if self.query_type != "out_of_scope" and "text" not in mods:
            mods.append("text")  # text context is always useful
        return mods


class SubQuestions(BaseModel):
    sub_questions: list[str] = Field(min_length=1)


class RewrittenQuery(BaseModel):
    query: str


class ClaimCheck(BaseModel):
    claim: str
    citations: list[str]
    unit_ids: list[str]
    supported: bool
    score: float
    method: str = "nli"
    inherited: bool = False


class Verification(BaseModel):
    faithfulness: float
    citation_accuracy: float
    n_claims: int
    claims: list[ClaimCheck]


class JudgeVerdicts(BaseModel):
    verdicts: list[bool]

"""Pluggable chat-LLM / VLM client.

``LLM_BACKEND=ollama`` talks to a local Ollama server; ``openai_compatible`` talks to any
``/v1/chat/completions`` endpoint (vLLM, LM Studio, OpenRouter, OpenAI, ...).
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from scholarlens.config import LLMCfg, get_settings
from scholarlens.utils import get_logger

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    def __init__(self, cfg: LLMCfg | None = None) -> None:
        self.cfg = cfg or get_settings().llm
        headers = {"Authorization": f"Bearer {self.cfg.api_key}"} if self.cfg.api_key else {}
        self._http = httpx.Client(timeout=self.cfg.timeout_s, headers=headers)

    # ------------------------------------------------------------------ core
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        json_mode: bool = False,
        images: list[bytes] | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        model = model or self.cfg.model
        if self.cfg.backend == "ollama":
            return self._ollama(messages, json_mode, images, model, max_tokens, temperature)
        return self._openai(messages, json_mode, images, model, max_tokens, temperature)

    def stream(
        self, messages: list[dict[str, Any]], *, model: str | None = None, max_tokens: int | None = None
    ) -> Iterator[str]:
        model = model or self.cfg.model
        if self.cfg.backend == "ollama":
            payload = self._ollama_payload(messages, False, None, model, max_tokens, None)
            payload["stream"] = True
            with self._http.stream("POST", f"{self.cfg.base_url}/api/chat", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        chunk = json.loads(line)
                        if delta := chunk.get("message", {}).get("content"):
                            yield delta
        else:
            payload = self._openai_payload(messages, False, None, model, max_tokens, None)
            payload["stream"] = True
            with self._http.stream("POST", self._openai_url(), json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        delta = json.loads(line[6:])["choices"][0].get("delta", {}).get("content")
                        if delta:
                            yield delta

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: type[T],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> tuple[T, LLMResponse]:
        """Chat in JSON mode and validate against a Pydantic schema (one repair retry)."""
        msgs = list(messages)
        last_err: Exception | None = None
        for _ in range(retries + 1):
            resp = self.chat(msgs, json_mode=True, model=model, max_tokens=max_tokens)
            try:
                return schema.model_validate(extract_json(resp.text)), resp
            except (ValidationError, ValueError) as e:
                last_err = e
                msgs = [
                    *messages,
                    {"role": "assistant", "content": resp.text},
                    {
                        "role": "user",
                        "content": f"Invalid output ({e}). Return ONLY valid JSON for the schema.",
                    },
                ]
        raise ValueError(f"LLM did not produce valid {schema.__name__}: {last_err}")

    def unload(self, model: str) -> None:
        """Free memory held by a model (Ollama only)."""
        if self.cfg.backend != "ollama":
            return
        try:
            self._http.post(f"{self.cfg.base_url}/api/generate", json={"model": model, "keep_alive": 0})
        except httpx.HTTPError as e:  # pragma: no cover - best effort
            log.warning("unload %s failed: %s", model, e)

    def health(self) -> bool:
        try:
            if self.cfg.backend == "ollama":
                return self._http.get(f"{self.cfg.base_url}/api/version", timeout=3).status_code == 200
            return self._http.get(
                self._openai_url().replace("/chat/completions", "/models"), timeout=5
            ).is_success
        except httpx.HTTPError:
            return False

    # -------------------------------------------------------------- backends
    def _ollama_payload(self, messages, json_mode, images, model, max_tokens, temperature) -> dict[str, Any]:  # type: ignore[no-untyped-def]
        msgs = [dict(m) for m in messages]
        if images:
            msgs[-1]["images"] = [base64.b64encode(b).decode() for b in images]
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "num_ctx": self.cfg.num_ctx,
                "num_predict": max_tokens or self.cfg.max_tokens,
                "seed": 0,
            },
        }
        if json_mode:
            payload["format"] = "json"
        return payload

    def _ollama(self, messages, json_mode, images, model, max_tokens, temperature) -> LLMResponse:  # type: ignore[no-untyped-def]
        payload = self._ollama_payload(messages, json_mode, images, model, max_tokens, temperature)
        r = self._http.post(f"{self.cfg.base_url}/api/chat", json=payload)
        r.raise_for_status()
        d = r.json()
        return LLMResponse(
            text=d["message"]["content"],
            prompt_tokens=d.get("prompt_eval_count", 0),
            completion_tokens=d.get("eval_count", 0),
            raw=d,
        )

    def _openai_url(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")

    def _openai_payload(self, messages, json_mode, images, model, max_tokens, temperature) -> dict[str, Any]:  # type: ignore[no-untyped-def]
        msgs = [dict(m) for m in messages]
        if images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": msgs[-1]["content"]}]
            for b in images:
                url = "data:image/png;base64," + base64.b64encode(b).decode()
                parts.append({"type": "image_url", "image_url": {"url": url}})
            msgs[-1]["content"] = parts
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _openai(self, messages, json_mode, images, model, max_tokens, temperature) -> LLMResponse:  # type: ignore[no-untyped-def]
        r = self._http.post(
            self._openai_url(),
            json=self._openai_payload(messages, json_mode, images, model, max_tokens, temperature),
        )
        r.raise_for_status()
        d = r.json()
        usage = d.get("usage") or {}
        return LLMResponse(
            text=d["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=d,
        )


_JSON_RE = re.compile(r"\{.*\}|\[.*\]", re.S)


def extract_json(text: str) -> Any:
    """Parse JSON from an LLM reply, tolerating markdown fences and surrounding prose."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m:
            raise ValueError(f"no JSON found in: {text[:200]!r}") from None
        return json.loads(m.group(0))


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client

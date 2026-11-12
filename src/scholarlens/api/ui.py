"""Gradio UI: streaming answer, inline cited figures/tables, expandable retrieval trace.

Talks to the FastAPI service (``api.api_url`` in config.yaml / ``SCHOLARLENS_API__API_URL``).
"""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import Iterator
from typing import Any

import gradio as gr
import httpx
from PIL import Image

from scholarlens.config import get_settings

S = get_settings()
API = S.api.api_url.rstrip("/")

EXAMPLES = [
    "What does Figure 5 of the DDPM paper show about rate and distortion?",
    "What FID does DDPM report on CIFAR10 unconditional generation?",
    "How does classifier-free guidance trade off sample quality and diversity?",
    "Compare how PANet and PFENet use support features for few-shot segmentation.",
    "What is the 1-shot mIoU of HSNet on PASCAL-5i?",
]


def _sse(question: str, session_id: str) -> Iterator[dict[str, Any]]:
    payload = {"question": question, "session_id": session_id, "stream": True}
    with httpx.Client(timeout=None) as c, c.stream("POST", f"{API}/ask", json=payload) as r:
        r.raise_for_status()
        event, data = None, []
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
            elif not line and data:
                yield {"event": event, **json.loads("\n".join(data))}
                event, data = None, []


def _image(unit_id: str) -> Image.Image | None:
    try:
        r = httpx.get(f"{API}/sources/{unit_id}", params={"format": "image"}, timeout=20)
        if r.headers.get("content-type", "").startswith("image/"):
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    except httpx.HTTPError:
        pass
    return None


def _sources_md(result: dict[str, Any]) -> str:
    if not result.get("citations"):
        return "_No citations._"
    rows = ["| Citation | Paper | Type |", "|---|---|---|"]
    for c in result["citations"]:
        rows.append(
            f"| `{c['tag']}` | {(c.get('title') or c['paper_id'])[:70]} | {c.get('modality') or '?'} |"
        )
    return "\n".join(rows)


def ask(
    question: str, session_id: str
) -> Iterator[tuple[str, str, list[tuple[Image.Image, str]], str, dict[str, Any]]]:
    if not question.strip():
        yield "", "", [], "", {}
        return
    answer, status = "", "Routing…"
    yield answer, status, [], "", {}
    try:
        for ev in _sse(question, session_id):
            kind = ev["event"]
            if kind == "route":
                rt = ev["route"]
                status = f"Route: **{rt['query_type']}** · searching {', '.join(rt.get('modalities') or [])}"
            elif kind == "retrieval":
                status += f" · retrieved {len(ev['ids'])} passages"
            elif kind == "answer_start":
                answer = ""
                if ev.get("attempt"):
                    status += f" · retry {ev['attempt']}"
            elif kind == "token":
                answer += ev["text"]
            elif kind == "verification":
                status += f" · faithfulness {ev['faithfulness']:.2f}"
            elif kind == "retry":
                status += f" · low faithfulness → rewriting query: _{ev['query']}_"
            elif kind == "error":
                yield f"**Error:** {ev['error']}", status, [], "", {}
                return
            elif kind == "final":
                res = ev["result"]
                gallery = []
                for c in res["citations"]:
                    if (
                        c.get("unit_id")
                        and c.get("modality") in ("figure", "table")
                        and (img := _image(c["unit_id"]))
                    ):
                        gallery.append((img, c["tag"]))
                v = res.get("verification") or {}
                status = (
                    f"Route: **{res['route']['query_type'] if res['route'] else '?'}** · "
                    f"retries: {res['retries']} · faithfulness: {v.get('faithfulness', 'n/a')} · "
                    f"citation accuracy: {v.get('citation_accuracy', 'n/a')} · "
                    f"latency: {res['trace']['total_latency_ms'] / 1000:.1f}s"
                    + (" · **abstained**" if res["abstained"] else "")
                )
                trace = {
                    "spans": res["trace"]["spans"],
                    "sub_questions": res["sub_questions"],
                    "contexts": [{k: c[k] for k in ("id", "citation", "modality")} for c in res["contexts"]],
                    "verification": v,
                }
                yield res["answer"], status, gallery, _sources_md(res), trace
                return
            yield answer, status, [], "", {}
    except httpx.HTTPError as e:
        yield f"**Could not reach the API at {API}:** {e}", status, [], "", {}


def build() -> gr.Blocks:
    with gr.Blocks(title="ScholarLens") as demo:
        session = gr.State(lambda: uuid.uuid4().hex)
        gr.Markdown(
            "# ScholarLens\nAsk questions about research papers on diffusion models and few-shot segmentation. "
            "Answers cite sources as `[paper_id, p.X, Fig.Y]` and are checked by a verifier."
        )
        with gr.Row():
            q = gr.Textbox(
                label="Question", placeholder="e.g. What does Figure 5 of DDPM show?", scale=5, lines=2
            )
            btn = gr.Button("Ask", variant="primary", scale=1)
        status = gr.Markdown()
        answer = gr.Markdown(label="Answer")
        gallery = gr.Gallery(label="Cited figures & tables", columns=3, height="auto", show_label=True)
        sources = gr.Markdown()
        with gr.Accordion("Retrieval trace", open=False):
            trace = gr.JSON()
        gr.Examples(EXAMPLES, inputs=q)
        outs = [answer, status, gallery, sources, trace]
        btn.click(ask, [q, session], outs)
        q.submit(ask, [q, session], outs)
    return demo


def main() -> None:
    build().queue().launch(server_name="0.0.0.0", server_port=S.api.ui_port)


if __name__ == "__main__":
    main()

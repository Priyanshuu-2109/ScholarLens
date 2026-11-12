"""ScholarLens agent graph (LangGraph).

START -> memory -> router --out_of_scope--> finalize -> END
                     |
                     v
                 decomposer -> retriever -> answerer -> verifier --ok--> finalize
                                   ^                       |
                                   |---- rewrite <--retry--|  (max_retries, widen retrieval)
                                                           |--fail--> finalize (abstain)
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from scholarlens.agent import prompts as P
from scholarlens.agent.citations import numeric_to_tags, parse_citations, resolve
from scholarlens.agent.memory import ConversationStore, get_conversations
from scholarlens.agent.schemas import RewrittenQuery, RouteDecision, SubQuestions, Verification
from scholarlens.agent.verifier import Verifier
from scholarlens.config import Settings, get_settings
from scholarlens.ingest.schema import Unit
from scholarlens.llm import LLMClient, get_llm
from scholarlens.retrieve.retriever import Filters, Retriever, get_retriever
from scholarlens.utils import get_logger, metrics
from scholarlens.utils.tracing import Trace

log = get_logger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    session_id: str | None
    history: list[dict[str, str]]
    query: str  # standalone (history-rewritten) query, rewritten again on retries
    route: RouteDecision
    sub_questions: list[str]
    contexts: list[Unit]
    retrieval_debug: dict[str, Any]
    answer: str
    verification: Verification | None
    attempt: int
    widen: int
    abstained: bool
    abstain_reason: str | None
    draft_answer: str
    filters: Filters | None
    trace: Trace
    on_event: Callable[[dict[str, Any]], None] | None


# --------------------------------------------------------------------- helpers
_FIG_HINT = re.compile(
    r"\b(fig(ure)?s?\.?|plot|curve|diagram|visuali[sz]|qualitative|illustrat|shown in the (figure|image))",
    re.I,
)
_TAB_HINT = re.compile(
    r"\b(table|FID|IS\b|mIoU|IoU|accuracy|score|how many|what (value|number)|hyper-?parameter|NFE|steps|parameters|batch size|learning rate)",
    re.I,
)
_CMP_HINT = re.compile(
    r"\b(compare|comparison|versus|vs\.?|differ|difference|both|better than|outperform)\b", re.I
)
_OOS_HINT = re.compile(
    r"\b(recipe|weather|football|cricket|stock price|movie|song|capital of|president)\b", re.I
)


def heuristic_route(q: str) -> RouteDecision:
    if _OOS_HINT.search(q):
        return RouteDecision(query_type="out_of_scope", reason="heuristic")
    if _CMP_HINT.search(q):
        return RouteDecision(
            query_type="comparison_multi_paper", needs_decomposition=True, reason="heuristic"
        )
    if _FIG_HINT.search(q):
        return RouteDecision(query_type="figure_question", reason="heuristic")
    if _TAB_HINT.search(q):
        return RouteDecision(query_type="table_lookup", reason="heuristic")
    return RouteDecision(query_type="factual_text", reason="heuristic")


def format_context(units: list[Unit], max_words: int = 260) -> str:
    blocks = []
    for i, u in enumerate(units, 1):
        if u.modality == "figure":
            body = f"(FIGURE) Caption: {u.caption}\nVisual description: {u.description or 'n/a'}"
        elif u.modality == "table":
            md = " ".join(u.markdown.split(" ")[: max_words * 2])
            body = f"(TABLE) {u.caption}\n{u.description}\n{md}"
        else:
            body = " ".join(u.text.split()[:max_words])
        blocks.append(f"[{i}] {u.title} ({u.citation()[1:-1]}) — {u.section}\n{body}")
    return "\n\n".join(blocks)


def _emit(state: AgentState, event: dict[str, Any]) -> None:
    cb = state.get("on_event")
    if cb:
        cb(event)


# ----------------------------------------------------------------------- nodes
class Nodes:
    def __init__(self, s: Settings, llm: LLMClient, retriever: Retriever, memory: ConversationStore) -> None:
        self.s = s
        self.llm = llm
        self.retriever = retriever
        self.memory = memory
        self.verifier = Verifier(s, llm, aliases=retriever.store.manifest.get("aliases", {}))

    def memory_node(self, state: AgentState) -> AgentState:
        q = state["question"]
        history = state.get("history") or self.memory.history(state.get("session_id"))
        with state["trace"].span("memory", turns=len(history) // 2) as sp:
            if not history:
                return {"query": q, "history": history, "attempt": 0, "widen": 0}
            convo = "\n".join(
                f"{m['role']}: {m['content'][:400]}" for m in history[-2 * self.s.agent.memory_turns :]
            )
            try:
                out, resp = self.llm.chat_json(
                    [
                        {"role": "system", "content": P.REWRITE_HISTORY_SYSTEM},
                        {"role": "user", "content": f"Conversation:\n{convo}\n\nFollow-up: {q}"},
                    ],
                    RewrittenQuery,
                    max_tokens=100,
                )
                sp.add_tokens(resp.prompt_tokens, resp.completion_tokens)
                query = out.query.strip() or q
            except Exception as e:
                log.warning("history rewrite failed: %s", e)
                query = q
            sp.meta["rewritten"] = query
        return {"query": query, "history": history, "attempt": 0, "widen": 0}

    def router(self, state: AgentState) -> AgentState:
        q = state["query"]
        with state["trace"].span("router") as sp:
            try:
                route, resp = self.llm.chat_json(
                    [{"role": "system", "content": P.ROUTER_SYSTEM}, {"role": "user", "content": q}],
                    RouteDecision,
                    max_tokens=120,
                )
                sp.add_tokens(resp.prompt_tokens, resp.completion_tokens)
            except Exception as e:
                log.warning("router LLM failed (%s); using heuristic", e)
                route = heuristic_route(q)
            sp.meta.update(route.model_dump())
        _emit(state, {"type": "route", "route": route.model_dump()})
        return {"route": route}

    def decomposer(self, state: AgentState) -> AgentState:
        route, q = state["route"], state["query"]
        with state["trace"].span("decomposer") as sp:
            subs = [q]
            if route.needs_decomposition or route.query_type == "comparison_multi_paper":
                try:
                    out, resp = self.llm.chat_json(
                        [
                            {
                                "role": "system",
                                "content": P.DECOMPOSE_SYSTEM.format(n=self.s.agent.max_subquestions),
                            },
                            {"role": "user", "content": q},
                        ],
                        SubQuestions,
                        max_tokens=200,
                    )
                    sp.add_tokens(resp.prompt_tokens, resp.completion_tokens)
                    subs = [x for x in out.sub_questions if x.strip()][: self.s.agent.max_subquestions] or [q]
                    if q not in subs:
                        subs = [q, *subs]  # keep the original query as one retrieval probe
                except Exception as e:
                    log.warning("decomposition failed: %s", e)
            sp.meta["sub_questions"] = subs
        return {"sub_questions": subs}

    def retrieve(self, state: AgentState) -> AgentState:
        route = state["route"]
        widen = state.get("widen", 0)
        subs = state.get("sub_questions") or [state["query"]]
        mods = route.effective_modalities() if widen == 0 else ["text", "figure", "table"]
        reserve = {"figure_question": {"figure": 2}, "table_lookup": {"table": 2}}.get(route.query_type, {})
        base_n = self.s.retrieval.top_n + 4 * widen
        per_sub = base_n if len(subs) == 1 else max(4, base_n // len(subs) + 1)
        overrides = {
            "fuse_k": self.s.retrieval.fuse_k * (1 + widen),
            "bm25_k": self.s.retrieval.bm25_k * (1 + widen),
            "dense_k": self.s.retrieval.dense_k * (1 + widen),
        }
        with state["trace"].span("retriever", modalities=mods, sub_questions=len(subs), widen=widen) as sp:
            with ThreadPoolExecutor(max_workers=min(4, len(subs))) as pool:
                results = list(
                    pool.map(
                        lambda sq: self.retriever.search(
                            sq,
                            modalities=mods,
                            top_n=per_sub,
                            filters=state.get("filters"),
                            min_per_modality=reserve,
                            overrides=overrides,
                        ),
                        subs,
                    )
                )
            # interleave per-sub-question results, dedupe
            seen: dict[str, Unit] = {}
            for rank in range(max(len(r.hits) for r in results)):
                for r in results:
                    if rank < len(r.hits) and r.hits[rank].unit.id not in seen:
                        seen[r.hits[rank].unit.id] = r.hits[rank].unit
            contexts = list(seen.values())[: base_n + 2 * (len(subs) - 1)]
            sp.retrieved_ids = [u.id for u in contexts]
            sp.meta["latency_ms"] = [r.debug["latency_ms"] for r in results]
        _emit(state, {"type": "retrieval", "ids": [u.id for u in contexts]})
        return {"contexts": contexts, "retrieval_debug": {"per_query": [r.debug for r in results]}}

    def answer(self, state: AgentState) -> AgentState:
        ctx = state["contexts"]
        q = state["question"] if state.get("attempt", 0) == 0 else state["query"]
        messages = [
            {"role": "system", "content": P.ANSWER_SYSTEM},
            {"role": "user", "content": P.ANSWER_USER.format(context=format_context(ctx), question=q)},
        ]
        with state["trace"].span("answerer", n_contexts=len(ctx), attempt=state.get("attempt", 0)) as sp:
            if state.get("on_event"):
                _emit(state, {"type": "answer_start", "attempt": state.get("attempt", 0)})
                parts = []
                for tok in self.llm.stream(messages):
                    parts.append(tok)
                    _emit(state, {"type": "token", "text": tok})
                text = "".join(parts)
                sp.add_tokens(sum(len(m["content"]) for m in messages) // 4, len(text) // 4)  # estimate
            else:
                resp = self.llm.chat(messages)
                text = resp.text
                sp.add_tokens(resp.prompt_tokens, resp.completion_tokens)
        return {"answer": numeric_to_tags(text.strip(), ctx)}

    def verify(self, state: AgentState) -> AgentState:
        answer = state["answer"]
        with state["trace"].span("verifier", mode=self.s.agent.verifier) as sp:
            if self.s.agent.verifier == "none":
                return {"verification": None}
            if "INSUFFICIENT_EVIDENCE" in answer or not answer:
                v = Verification(faithfulness=0.0, citation_accuracy=0.0, n_claims=0, claims=[])
            else:
                v, toks = self.verifier.verify(answer, state["contexts"])
                sp.add_tokens(*toks)
            sp.meta.update(
                {
                    "faithfulness": v.faithfulness,
                    "citation_accuracy": v.citation_accuracy,
                    "n_claims": v.n_claims,
                }
            )
        _emit(
            state,
            {
                "type": "verification",
                "faithfulness": v.faithfulness,
                "citation_accuracy": v.citation_accuracy,
            },
        )
        return {"verification": v}

    def rewrite(self, state: AgentState) -> AgentState:
        attempt = state.get("attempt", 0) + 1
        metrics.VERIFIER_RETRIES.inc()
        with state["trace"].span("rewrite", attempt=attempt) as sp:
            try:
                out, resp = self.llm.chat_json(
                    [
                        {"role": "system", "content": P.REWRITE_RETRY_SYSTEM},
                        {"role": "user", "content": state["query"]},
                    ],
                    RewrittenQuery,
                    max_tokens=100,
                )
                sp.add_tokens(resp.prompt_tokens, resp.completion_tokens)
                query = out.query.strip() or state["query"]
            except Exception:
                query = state["query"]
            sp.meta["query"] = query
        _emit(state, {"type": "retry", "attempt": attempt, "query": query})
        subs = [query, *[sq for sq in state.get("sub_questions", []) if sq != state["query"]]]
        return {"query": query, "attempt": attempt, "widen": state.get("widen", 0) + 1, "sub_questions": subs}

    def finalize(self, state: AgentState) -> AgentState:
        route = state.get("route")
        if route is not None and route.query_type == "out_of_scope":
            metrics.ABSTENTIONS.labels(reason="out_of_scope").inc()
            return {
                "answer": P.OUT_OF_SCOPE_TEXT,
                "abstained": True,
                "abstain_reason": "out_of_scope",
                "contexts": [],
            }
        v = state.get("verification")
        answer = state.get("answer", "")
        draft: AgentState = {"draft_answer": answer}
        if "INSUFFICIENT_EVIDENCE" in answer:
            metrics.ABSTENTIONS.labels(reason="answerer").inc()
            return {
                **draft,
                "answer": P.ABSTAIN_TEXT,
                "abstained": True,
                "abstain_reason": "answerer_insufficient",
            }
        if v is not None and v.faithfulness < self.s.agent.faithfulness_threshold:
            metrics.ABSTENTIONS.labels(reason="verifier").inc()
            return {
                **draft,
                "answer": P.ABSTAIN_TEXT,
                "abstained": True,
                "abstain_reason": f"verifier_faithfulness={v.faithfulness}",
            }
        return {**draft, "abstained": False, "abstain_reason": None}

    # ------------------------------------------------------------ edges
    def after_router(self, state: AgentState) -> str:
        return "finalize" if state["route"].query_type == "out_of_scope" else "decomposer"

    def after_verify(self, state: AgentState) -> str:
        v = state.get("verification")
        insufficient = "INSUFFICIENT_EVIDENCE" in state.get("answer", "")
        if v is None and not insufficient:
            return "finalize"  # verifier disabled
        ok = v is not None and v.faithfulness >= self.s.agent.faithfulness_threshold and not insufficient
        if ok or state.get("attempt", 0) >= self.s.agent.max_retries:
            return "finalize"
        return "rewrite"


def build_graph(nodes: Nodes) -> Any:
    g = StateGraph(AgentState)
    g.add_node("memory", nodes.memory_node)
    g.add_node("router", nodes.router)
    g.add_node("decomposer", nodes.decomposer)
    g.add_node("retriever", nodes.retrieve)
    g.add_node("answerer", nodes.answer)
    g.add_node("verifier", nodes.verify)
    g.add_node("rewrite", nodes.rewrite)
    g.add_node("finalize", nodes.finalize)
    g.add_edge(START, "memory")
    g.add_edge("memory", "router")
    g.add_conditional_edges(
        "router", nodes.after_router, {"finalize": "finalize", "decomposer": "decomposer"}
    )
    g.add_edge("decomposer", "retriever")
    g.add_edge("retriever", "answerer")
    g.add_edge("answerer", "verifier")
    g.add_conditional_edges("verifier", nodes.after_verify, {"finalize": "finalize", "rewrite": "rewrite"})
    g.add_edge("rewrite", "retriever")
    g.add_edge("finalize", END)
    return g.compile()


# --------------------------------------------------------------------- facade
class Agent:
    def __init__(
        self,
        s: Settings | None = None,
        llm: LLMClient | None = None,
        retriever: Retriever | None = None,
        index_name: str = "main",
    ) -> None:
        self.s = s or get_settings()
        self.llm = llm or (get_llm() if s is None else LLMClient(self.s.llm))
        self.retriever = retriever or get_retriever(self.s, index_name)
        self.memory = get_conversations(self.s.agent.memory_turns)
        self.nodes = Nodes(self.s, self.llm, self.retriever, self.memory)
        self.graph = build_graph(self.nodes)

    def mermaid(self) -> str:
        return str(self.graph.get_graph().draw_mermaid())

    def run(
        self,
        question: str,
        *,
        session_id: str | None = None,
        filters: Filters | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        write_trace: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = Trace(query=question)
        state: AgentState = {
            "question": question,
            "session_id": session_id,
            "trace": trace,
            "filters": filters,
            "on_event": on_event,
        }
        final: AgentState = self.graph.invoke(state, {"recursion_limit": 40})
        out = self._package(final, trace)
        metrics.REQUEST_LATENCY.observe(time.perf_counter() - t0)
        metrics.REQUESTS.labels(route=out["route"]["query_type"] if out["route"] else "unknown").inc()
        if session_id:
            self.memory.add(session_id, question, out["answer"])
        if write_trace:
            trace.write(self.s.p.traces_dir)
        return out

    def stream(self, question: str, **kw: Any) -> Iterator[dict[str, Any]]:
        """Run in a worker thread and yield events (route, retrieval, tokens, retry, final)."""
        import queue
        import threading

        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        result: dict[str, Any] = {}

        def work() -> None:
            try:
                result.update(self.run(question, on_event=q.put, **kw))
                q.put({"type": "final", "result": result})
            except Exception as e:  # pragma: no cover
                log.exception("agent failed")
                q.put({"type": "error", "error": repr(e)})
            finally:
                q.put(None)

        threading.Thread(target=work, daemon=True).start()
        while (ev := q.get()) is not None:
            yield ev

    def _package(self, st: AgentState, trace: Trace) -> dict[str, Any]:
        contexts = st.get("contexts", [])
        answer = st.get("answer", "")
        cited: list[dict[str, Any]] = []
        if not st.get("abstained"):
            seen = set()
            for c in parse_citations(answer):
                u = resolve(c, contexts)
                key = (c.tag(), u.id if u else None)
                if key in seen:
                    continue
                seen.add(key)
                cited.append(
                    {
                        "tag": c.tag(),
                        "unit_id": u.id if u else None,
                        "paper_id": c.paper_id,
                        "title": u.title if u else None,
                        "page": c.page,
                        "figure_id": c.figure_id,
                        "modality": u.modality if u else None,
                        "image_path": u.image_path if u else None,
                        "resolved": u is not None,
                    }
                )
        v = st.get("verification")
        route = st.get("route")
        return {
            "question": st["question"],
            "query": st.get("query"),
            "answer": answer,
            "draft_answer": st.get("draft_answer", answer),
            "abstained": bool(st.get("abstained")),
            "abstain_reason": st.get("abstain_reason"),
            "route": route.model_dump() if route else None,
            "sub_questions": st.get("sub_questions", []),
            "citations": cited,
            "contexts": [
                {
                    "id": u.id,
                    "citation": u.citation(),
                    "modality": u.modality,
                    "title": u.title,
                    "text": u.text[:1200],
                    "image_path": u.image_path,
                }
                for u in contexts
            ],
            "verification": v.model_dump() if v else None,
            "retries": st.get("attempt", 0),
            "trace": trace.to_dict(),
        }


_agents: dict[str, Agent] = {}


def get_agent(index_name: str = "main") -> Agent:
    if index_name not in _agents:
        _agents[index_name] = Agent(index_name=index_name)
    return _agents[index_name]


def run_agent(question: str, **kw: Any) -> dict[str, Any]:
    return get_agent().run(question, **kw)

"""Evaluation runners: retrieval-only and end-to-end system runs, with MLflow logging.

Raw per-question outputs are appended to ``eval/results/raw/<label>.jsonl`` as they are produced,
so long runs can be resumed (already-answered question ids are skipped).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from scholarlens.config import Settings
from scholarlens.eval.metrics import mean, percentile, retrieval_scores
from scholarlens.utils import get_logger

log = get_logger(__name__)


def git_sha(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def _raw_path(s: Settings, label: str) -> Path:
    p = s.root / s.eval.results_dir / "raw" / f"{label}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines()) if r.get("id")}


# ------------------------------------------------------------------ retrieval
def run_retrieval(
    s: Settings,
    items: list[dict[str, Any]],
    label: str,
    *,
    overrides: dict[str, Any] | None = None,
    modalities: list[str] | None = None,
    index_name: str = "main",
) -> dict[str, Any]:
    from scholarlens.retrieve.retriever import Retriever

    r = Retriever(s, index_name=index_name)
    ks = s.eval.k_values
    rows = []
    for it in tqdm(items, desc=f"retrieval:{label}", leave=False):
        if not it["gold_sources"]:
            continue
        t0 = time.perf_counter()
        res = r.search(it["question"], modalities=modalities, top_n=max(ks), overrides=overrides)
        lat = (time.perf_counter() - t0) * 1000
        sc = retrieval_scores([h.unit for h in res.hits], it["gold_sources"], ks)
        rows.append(
            {"id": it["id"], "modality": it["modality"], "latency_ms": lat, **sc, "retrieved": res.ids}
        )
    summary = summarize_retrieval(rows, ks)
    summary.update(
        {
            "label": label,
            "kind": "retrieval",
            "overrides": overrides or {},
            "modalities": modalities,
            "index": index_name,
            "n": len(rows),
        }
    )
    path = _raw_path(s, label)
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    return summary


def summarize_retrieval(rows: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    metrics = [f"recall@{k}" for k in ks] + ["mrr", "ndcg@10"]
    out: dict[str, Any] = {"overall": {m: round(mean([r[m] for r in rows]), 4) for m in metrics}}
    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_mod[r["modality"]].append(r)
    out["by_modality"] = {
        mod: {m: round(mean([r[m] for r in rs]), 4) for m in metrics} | {"n": len(rs)}
        for mod, rs in by_mod.items()
    }
    out["latency_ms_p50"] = round(percentile([r["latency_ms"] for r in rows], 50), 1)
    return out


# --------------------------------------------------------------------- system
def run_system(
    s: Settings,
    items: list[dict[str, Any]],
    label: str,
    *,
    judge: bool = True,
    index_name: str = "main",
) -> dict[str, Any]:
    from scholarlens.agent.graph import Agent
    from scholarlens.agent.verifier import Verifier
    from scholarlens.eval.judge import Judge
    from scholarlens.llm import LLMClient
    from scholarlens.retrieve.encoders import get_text_encoder
    from scholarlens.retrieve.retriever import Retriever

    llm = LLMClient(s.llm)
    retriever = Retriever(s, index_name=index_name)
    agent = Agent(s, llm=llm, retriever=retriever)
    cite_checker = Verifier(s, llm, mode="hybrid", aliases=retriever.store.manifest.get("aliases", {}))
    j = Judge(llm, get_text_encoder(s))
    path = _raw_path(s, label)
    done = _load_done(path)
    rows = list(done.values())
    with path.open("a") as f:
        for it in tqdm([x for x in items if x["id"] not in done], desc=f"system:{label}"):
            t0 = time.perf_counter()
            try:
                out = agent.run(it["question"], write_trace=False)
            except Exception as e:
                log.exception("agent failed on %s", it["id"])
                out = {
                    "answer": "",
                    "abstained": True,
                    "abstain_reason": f"error:{e!r}",
                    "contexts": [],
                    "route": None,
                    "retries": 0,
                    "verification": None,
                    "trace": {"spans": []},
                    "draft_answer": "",
                }
            latency = time.perf_counter() - t0
            units = [
                retriever.store.units[c["id"]] for c in out["contexts"] if c["id"] in retriever.store.units
            ]
            ctx_texts = [
                u.text if u.modality == "text" else f"{u.caption}\n{u.description}\n{u.markdown[:1500]}"
                for u in units
            ]
            row: dict[str, Any] = {
                "id": it["id"],
                "question": it["question"],
                "modality": it["modality"],
                "difficulty": it.get("difficulty"),
                "gold_answer": it["gold_answer"],
                "answer": out["answer"],
                "draft_answer": out.get("draft_answer", out["answer"]),
                "abstained": out["abstained"],
                "abstain_reason": out.get("abstain_reason"),
                "route": (out.get("route") or {}).get("query_type"),
                "retries": out.get("retries", 0),
                "latency_s": round(latency, 2),
                "node_latency_ms": {sp["node"]: sp["latency_ms"] for sp in out["trace"]["spans"]},
                "tokens": sum(sp["prompt_tokens"] + sp["completion_tokens"] for sp in out["trace"]["spans"]),
                "contexts": [c["id"] for c in out["contexts"]],
                "agent_verification": out.get("verification"),
            }
            if it["gold_sources"]:
                row.update(
                    {
                        f"ctx_{k}": v
                        for k, v in retrieval_scores(units, it["gold_sources"], s.eval.k_values).items()
                    }
                )
            if judge and it["modality"] != "unanswerable":
                ans = row["answer"] if not row["abstained"] else ""
                row["correctness"] = (
                    j.correctness(it["question"], it["gold_answer"], row["answer"])
                    if not row["abstained"]
                    else 0.0
                )
                row["faithfulness"] = j.faithfulness(ans, ctx_texts) if ans else None
                row["answer_relevancy"] = j.answer_relevancy(it["question"], ans) if ans else None
                row["context_precision"] = j.context_precision(it["question"], it["gold_answer"], ctx_texts)
                row["context_recall"] = j.context_recall(it["gold_answer"], ctx_texts)
                if ans:
                    v, _ = cite_checker.verify(ans, units)
                    row["citation_accuracy"] = (
                        v.citation_accuracy if any(c.citations for c in v.claims) else None
                    )
                    row["n_citations"] = sum(len(c.citations) for c in v.claims if not c.inherited)
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            rows.append(row)
    summary = summarize_system(rows)
    summary.update({"label": label, "kind": "system", "n": len(rows), "judge_tokens": j.tokens})
    return summary


def summarize_system(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["modality"] != "unanswerable"]
    una = [r for r in rows if r["modality"] == "unanswerable"]
    gen_metrics = [
        "correctness",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "citation_accuracy",
    ]

    def agg(rs: list[dict[str, Any]]) -> dict[str, Any]:
        d = {m: round(mean([r.get(m) for r in rs]), 4) for m in gen_metrics}
        d["abstention_rate"] = round(mean([float(r["abstained"]) for r in rs]), 4) if rs else float("nan")
        d["n"] = len(rs)
        return d

    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in ans:
        by_mod[r["modality"]].append(r)
    abst = [r for r in rows if r["abstained"]]
    lat = [r["latency_s"] for r in rows]
    out = {
        "overall": agg(ans),
        "by_modality": {m: agg(rs) for m, rs in sorted(by_mod.items())},
        "system": {
            "latency_p50_s": round(percentile(lat, 50), 2),
            "latency_p95_s": round(percentile(lat, 95), 2),
            "abstention_rate_all": round(mean([float(r["abstained"]) for r in rows]), 4),
            "abstention_precision": round(sum(r["modality"] == "unanswerable" for r in abst) / len(abst), 4)
            if abst
            else float("nan"),
            "abstention_recall_unanswerable": round(mean([float(r["abstained"]) for r in una]), 4)
            if una
            else float("nan"),
            "verifier_retry_rate": round(mean([float(r["retries"] > 0) for r in rows]), 4),
            "mean_retries": round(mean([r["retries"] for r in rows]), 3),
            "mean_tokens": round(mean([r["tokens"] for r in rows]), 1),
            "route_accuracy_unanswerable_oos": round(
                mean(
                    [
                        float(r["route"] == "out_of_scope")
                        for r in una
                        if r.get("difficulty") == "out_of_scope"
                    ]
                ),
                4,
            )
            if una
            else float("nan"),
        },
    }
    ctx_keys = [k for k in (rows[0] if rows else {}) if k.startswith("ctx_")]
    out["context_retrieval"] = {k: round(mean([r.get(k) for r in ans]), 4) for k in ctx_keys}
    node_lat: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        for n, v in r.get("node_latency_ms", {}).items():
            node_lat[n].append(v)
    out["node_latency_ms_p50"] = {n: round(percentile(v, 50), 1) for n, v in node_lat.items()}
    return out


# --------------------------------------------------------------------- mlflow
def log_mlflow(s: Settings, summary: dict[str, Any], params: dict[str, Any], artifacts: list[Path]) -> None:
    try:
        import mlflow
    except ImportError:  # pragma: no cover
        log.warning("mlflow not installed; skipping")
        return
    uri = s.eval.mlflow_tracking_uri
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        db = s.root / uri[len("sqlite:///") :]
        db.parent.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{db}"
    try:
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(s.eval.experiment) is None:
            mlflow.create_experiment(
                s.eval.experiment, artifact_location=(s.root / "mlruns" / "artifacts").as_uri()
            )
        mlflow.set_experiment(s.eval.experiment)
        _log_run(mlflow, s, summary, params, artifacts)
    except Exception as e:  # tracking must never abort an evaluation
        log.warning("MLflow logging failed: %s", e)


def _log_run(
    mlflow: Any, s: Settings, summary: dict[str, Any], params: dict[str, Any], artifacts: list[Path]
) -> None:
    with mlflow.start_run(run_name=summary["label"]):
        mlflow.set_tags(
            {
                "git_sha": git_sha(s.root),
                "kind": summary.get("kind", ""),
                "llm": s.llm.model,
                "backend": s.llm.backend,
            }
        )
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        flat: dict[str, float] = {}

        def walk(prefix: str, d: Any) -> None:
            if isinstance(d, dict):
                for k, v in d.items():
                    walk(f"{prefix}.{k}" if prefix else str(k), v)
            elif isinstance(d, (int, float)) and d == d:  # skip NaN
                flat[prefix.replace("@", "_at_")] = float(d)

        walk(
            "",
            {
                k: v
                for k, v in summary.items()
                if k
                in (
                    "overall",
                    "by_modality",
                    "system",
                    "context_retrieval",
                    "node_latency_ms_p50",
                    "latency_ms_p50",
                )
            },
        )
        mlflow.log_metrics(flat)
        for a in artifacts:
            if a.exists():
                mlflow.log_artifact(str(a))

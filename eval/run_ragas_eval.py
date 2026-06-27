"""Run Ragas evaluations against the local chat API.

Usage:
    python eval/run_ragas_eval.py --base-url http://127.0.0.1:8001
    python eval/run_ragas_eval.py --metrics faithfulness,context_precision,context_recall

Install optional dependencies first:
    pip install -r requirements-ragas.txt
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import requests
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass


DEFAULT_QUESTIONS = Path(__file__).with_name("questions.example.jsonl")
DEFAULT_REPORT_DIR = Path(__file__).with_name("reports")
DEFAULT_METRICS = "faithfulness,context_precision"


def load_ragas():
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as exc:  # pragma: no cover - exercised by users without optional deps
        raise SystemExit(
            "Ragas dependencies are not installed. Run: pip install -r requirements-ragas.txt"
        ) from exc
    return EvaluationDataset, evaluate, LangchainLLMWrapper, LangchainEmbeddingsWrapper


def load_questions(path: Path) -> List[Dict[str, Any]]:
    questions = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no} is not valid JSON: {exc}") from exc
        if not item.get("question"):
            raise ValueError(f"{path}:{line_no} is missing question")
        item.setdefault("id", f"case_{line_no}")
        item.setdefault("filters", {})
        questions.append(item)
    return questions


def build_payload(case: Dict[str, Any], session_prefix: str) -> Dict[str, Any]:
    payload = {
        "question": case["question"],
        "session_id": f"{session_prefix}_{case['id']}",
        "use_history": False,
    }
    payload.update(case.get("filters") or {})
    return payload


def run_case(base_url: str, case: Dict[str, Any], session_prefix: str, timeout: int) -> Dict[str, Any]:
    started = time.perf_counter()
    response = requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json=build_payload(case, session_prefix),
        timeout=timeout,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.raise_for_status()
    data = response.json()
    sources = data.get("sources", []) or []

    return {
        "id": case["id"],
        "question": case["question"],
        "answer": data.get("answer", ""),
        "reference": case.get("reference") or case.get("ground_truth") or "",
        "contexts": [
            str(source.get("content", "")).strip()
            for source in sources
            if str(source.get("content", "")).strip()
        ],
        "actual_sources": [
            {
                "source": source.get("source"),
                "chunk_id": source.get("chunk_id"),
                "vector_score": source.get("vector_score"),
                "keyword_score": source.get("keyword_score"),
                "hybrid_score": source.get("hybrid_score"),
                "rerank_score": source.get("rerank_score"),
            }
            for source in sources
        ],
        "success": bool(data.get("success")),
        "knowledge_sufficient": bool(data.get("knowledge_sufficient")),
        "rewritten_query": data.get("rewritten_query"),
        "latency_ms": latency_ms,
    }


def metric_class(*names: str):
    modules = ("ragas.metrics", "ragas.metrics.collections")
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in names:
            cls = getattr(module, name, None)
            if cls is not None:
                return cls
    raise ImportError(f"Could not find any Ragas metric class: {', '.join(names)}")


def parse_metric_names(raw: str) -> List[str]:
    return [item.strip().lower() for item in raw.split(",") if item.strip()]


def build_evaluator_llm(provider: str, model: Optional[str], base_url: Optional[str], llm_wrapper):
    provider = provider.lower()
    if provider == "deepseek":
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required for --evaluator-provider deepseek")
        chat_model = ChatOpenAI(
            api_key=api_key,
            base_url=base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=model or os.environ.get("RAGAS_EVALUATOR_MODEL", "deepseek-chat"),
            temperature=0,
        )
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for --evaluator-provider openai")
        chat_model = ChatOpenAI(
            api_key=api_key,
            model=model or os.environ.get("RAGAS_EVALUATOR_MODEL", "gpt-4o-mini"),
            temperature=0,
        )
    else:
        raise ValueError("--evaluator-provider must be deepseek or openai")
    return llm_wrapper(chat_model)


def build_evaluator_embeddings(provider: str, model: Optional[str], embeddings_wrapper):
    provider = provider.lower()
    if provider != "openai" or not os.environ.get("OPENAI_API_KEY"):
        return None
    embeddings = OpenAIEmbeddings(model=model or os.environ.get("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small"))
    return embeddings_wrapper(embeddings)


def metric_kwargs(cls, llm, embeddings=None) -> Dict[str, Any]:
    kwargs = {}
    init_vars = getattr(cls, "__dataclass_fields__", {})
    try:
        init_params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        init_params = {}
    if "llm" in init_vars or "llm" in init_params:
        kwargs["llm"] = llm
    if embeddings is not None and ("embeddings" in init_vars or "embeddings" in init_params):
        kwargs["embeddings"] = embeddings
    return kwargs


def build_metrics(names: Sequence[str], has_references: bool, llm, embeddings=None):
    metrics = []
    skipped = []
    for name in names:
        if name == "faithfulness":
            cls = metric_class("Faithfulness")
        elif name == "context_precision":
            if has_references:
                cls = metric_class("ContextPrecision", "LLMContextPrecisionWithReference")
            else:
                cls = metric_class(
                    "LLMContextPrecisionWithoutReference",
                    "ContextPrecisionWithoutReference",
                    "ContextUtilization",
                )
        elif name == "context_recall":
            if not has_references:
                skipped.append("context_recall requires `reference` in every question case")
                continue
            cls = metric_class("LLMContextRecall", "ContextRecall")
        elif name in {"answer_relevancy", "answer_relevance"}:
            if embeddings is None:
                skipped.append("answer_relevancy requires OpenAI embeddings; set OPENAI_API_KEY or omit it")
                continue
            cls = metric_class("AnswerRelevancy", "ResponseRelevancy")
        else:
            skipped.append(f"unknown metric: {name}")
            continue
        metrics.append(cls(**metric_kwargs(cls, llm, embeddings)))
    if not metrics:
        raise ValueError(f"No runnable Ragas metrics selected. Skipped: {skipped}")
    return metrics, skipped


def to_ragas_dataset(results: Iterable[Dict[str, Any]], evaluation_dataset_cls):
    rows = []
    for result in results:
        row = {
            "user_input": result["question"],
            "response": result["answer"],
            "retrieved_contexts": result["contexts"],
        }
        if result.get("reference"):
            row["reference"] = result["reference"]
        rows.append(row)
    return evaluation_dataset_cls.from_list(rows)


def result_to_rows(result) -> List[Dict[str, Any]]:
    if hasattr(result, "to_pandas"):
        return result.to_pandas().to_dict(orient="records")
    if hasattr(result, "to_dict"):
        data = result.to_dict()
        if isinstance(data, dict):
            keys = list(data)
            row_count = len(next(iter(data.values()), []))
            return [{key: data[key][i] for key in keys} for i in range(row_count)]
    raise TypeError("Unsupported Ragas result object; cannot convert to rows")


def summarize_scores(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ignored = {"user_input", "response", "retrieved_contexts", "reference"}
    summary = {}
    for key in rows[0].keys() if rows else []:
        if key in ignored:
            continue
        values = [row.get(key) for row in rows]
        numeric = [float(value) for value in values if isinstance(value, (int, float))]
        if numeric:
            summary[key] = round(sum(numeric) / len(numeric), 4)
    return summary


def default_provider() -> str:
    configured = os.environ.get("RAGAS_EVALUATOR_PROVIDER")
    if configured:
        return configured
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek"
    return "openai"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Ragas eval cases against /api/chat.")
    parser.add_argument("--base-url", default=os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--metrics", default=os.environ.get("RAGAS_METRICS", DEFAULT_METRICS))
    parser.add_argument("--evaluator-provider", default=default_provider(), choices=["deepseek", "openai"])
    parser.add_argument("--evaluator-model", default=os.environ.get("RAGAS_EVALUATOR_MODEL"))
    parser.add_argument("--evaluator-base-url", default=os.environ.get("RAGAS_EVALUATOR_BASE_URL"))
    parser.add_argument("--embedding-model", default=os.environ.get("RAGAS_EMBEDDING_MODEL"))
    args = parser.parse_args()
    EvaluationDataset, evaluate, LangchainLLMWrapper, LangchainEmbeddingsWrapper = load_ragas()

    questions_path = Path(args.questions)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    session_prefix = datetime.now().strftime("ragas_eval_%Y%m%d_%H%M%S")

    cases = load_questions(questions_path)
    results = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Collecting: {case['id']} - {case['question']}")
        try:
            result = run_case(args.base_url, case, session_prefix, args.timeout)
        except Exception as exc:
            result = {
                "id": case.get("id"),
                "question": case.get("question"),
                "answer": "",
                "reference": case.get("reference") or "",
                "contexts": [],
                "success": False,
                "error": str(exc),
            }
        results.append(result)

    successful = [item for item in results if item.get("success")]
    if not successful:
        raise SystemExit("No successful chat responses collected; cannot run Ragas.")

    has_references = all(bool(item.get("reference")) for item in successful)
    evaluator_llm = build_evaluator_llm(
        args.evaluator_provider,
        args.evaluator_model,
        args.evaluator_base_url,
        LangchainLLMWrapper,
    )
    evaluator_embeddings = build_evaluator_embeddings(
        args.evaluator_provider,
        args.embedding_model,
        LangchainEmbeddingsWrapper,
    )
    metrics, skipped = build_metrics(parse_metric_names(args.metrics), has_references, evaluator_llm, evaluator_embeddings)
    ragas_dataset = to_ragas_dataset(successful, EvaluationDataset)

    ragas_result = evaluate(
        dataset=ragas_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False,
    )
    score_rows = result_to_rows(ragas_result)
    for result, scores in zip(successful, score_rows):
        result["ragas_scores"] = {
            key: value
            for key, value in scores.items()
            if key not in {"user_input", "response", "retrieved_contexts", "reference"}
        }

    report = {
        "created_at": datetime.now().isoformat(),
        "base_url": args.base_url,
        "questions": str(questions_path),
        "metrics": [getattr(metric, "name", metric.__class__.__name__) for metric in metrics],
        "skipped_metrics": skipped,
        "summary": {
            "total": len(cases),
            "successful": len(successful),
            "avg_latency_ms": round(
                sum(item.get("latency_ms", 0) for item in successful) / len(successful),
                2,
            ),
            "ragas": summarize_scores(score_rows),
        },
        "results": results,
    }

    report_path = report_dir / f"ragas_report_{session_prefix}.json"
    latest_path = report_dir / "ragas_latest.json"
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(report_text, encoding="utf-8")
    latest_path.write_text(report_text, encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if skipped:
        print("Skipped metrics:")
        for item in skipped:
            print(f"- {item}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


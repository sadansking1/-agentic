"""Run lightweight RAG evaluations against the local chat API.

Usage:
    python eval/run_eval.py --base-url http://127.0.0.1:8001
    python eval/run_eval.py --questions eval/questions.example.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List

import requests


DEFAULT_QUESTIONS = Path(__file__).with_name("questions.example.jsonl")
DEFAULT_REPORT_DIR = Path(__file__).with_name("reports")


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
        item.setdefault("expected_sources", [])
        item.setdefault("expected_keywords", [])
        item.setdefault("filters", {})
        questions.append(item)
    return questions


def contains_any(text: str, expected_items: Iterable[str]) -> bool:
    text = (text or "").lower()
    return any(str(item).lower() in text for item in expected_items if str(item).strip())


def contains_all(text: str, expected_items: Iterable[str]) -> bool:
    text = text or ""
    return all(str(item) in text for item in expected_items if str(item).strip())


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
    payload = build_payload(case, session_prefix)
    response = requests.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=timeout)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.raise_for_status()
    data = response.json()

    answer = data.get("answer", "")
    source_text = "\n".join(
        f"{source.get('source', '')}\n{source.get('content', '')}"
        for source in data.get("sources", [])
    )
    expected_sources = case.get("expected_sources", [])
    expected_keywords = case.get("expected_keywords", [])
    source_hit = True if not expected_sources else contains_any(source_text, expected_sources)
    keyword_hit = True if not expected_keywords else contains_all(answer, expected_keywords)
    passed = bool(data.get("success")) and source_hit and keyword_hit

    return {
        "id": case["id"],
        "question": case["question"],
        "passed": passed,
        "success": bool(data.get("success")),
        "knowledge_sufficient": bool(data.get("knowledge_sufficient")),
        "source_hit": source_hit,
        "keyword_hit": keyword_hit,
        "latency_ms": latency_ms,
        "expected_sources": expected_sources,
        "expected_keywords": expected_keywords,
        "actual_sources": [
            {
                "source": source.get("source"),
                "chunk_id": source.get("chunk_id"),
                "vector_score": source.get("vector_score"),
                "keyword_score": source.get("keyword_score"),
                "hybrid_score": source.get("hybrid_score"),
                "rerank_score": source.get("rerank_score"),
            }
            for source in data.get("sources", [])
        ],
        "rewritten_query": data.get("rewritten_query"),
        "answer_preview": answer[:500],
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total": 0, "pass_rate": 0}
    return {
        "total": total,
        "passed": sum(1 for item in results if item["passed"]),
        "pass_rate": round(sum(1 for item in results if item["passed"]) / total, 4),
        "source_hit_rate": round(sum(1 for item in results if item["source_hit"]) / total, 4),
        "keyword_hit_rate": round(sum(1 for item in results if item["keyword_hit"]) / total, 4),
        "avg_latency_ms": round(sum(item["latency_ms"] for item in results) / total, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG eval cases against /api/chat.")
    parser.add_argument("--base-url", default=os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    questions_path = Path(args.questions)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    session_prefix = datetime.now().strftime("eval_%Y%m%d_%H%M%S")

    cases = load_questions(questions_path)
    results = []
    for case in cases:
        try:
            result = run_case(args.base_url, case, session_prefix, args.timeout)
        except Exception as exc:
            result = {
                "id": case.get("id"),
                "question": case.get("question"),
                "passed": False,
                "error": str(exc),
            }
        results.append(result)
        status = "PASS" if result.get("passed") else "FAIL"
        print(f"[{status}] {result.get('id')} - {result.get('question')}")

    report = {
        "created_at": datetime.now().isoformat(),
        "base_url": args.base_url,
        "questions": str(questions_path),
        "summary": summarize(results),
        "results": results,
    }
    report_path = report_dir / f"report_{session_prefix}.json"
    latest_path = report_dir / "latest.json"
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(report_text, encoding="utf-8")
    latest_path.write_text(report_text, encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    return 0 if report["summary"].get("passed", 0) == report["summary"].get("total", 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())


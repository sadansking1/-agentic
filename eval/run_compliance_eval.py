"""Run compliance review evaluations against the local API.

Usage:
    python eval/run_compliance_eval.py --base-url http://127.0.0.1:8001
    python eval/run_compliance_eval.py --questions eval/compliance_questions.example.jsonl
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


DEFAULT_QUESTIONS = Path(__file__).with_name("compliance_questions.example.jsonl")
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
        if not item.get("contract_text"):
            raise ValueError(f"{path}:{line_no} is missing contract_text")
        item.setdefault("id", f"case_{line_no}")
        item.setdefault("contract_name", "测试合同")
        item.setdefault("expected_dimensions", [])
        item.setdefault("expected_findings_min", 0)
        item.setdefault("expected_keywords", [])
        item.setdefault("dimensions", [])
        item.setdefault("filters", {})
        questions.append(item)
    return questions


def contains_any(text: str, expected_items: Iterable[str]) -> bool:
    text = (text or "").lower()
    return any(str(item).lower() in text for item in expected_items if str(item).strip())


def contains_all(text: str, expected_items: Iterable[str]) -> bool:
    text = text or ""
    return all(str(item) in text for item in expected_items if str(item).strip())


def build_payload(case: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "contract_text": case["contract_text"],
        "contract_name": case.get("contract_name", "测试合同"),
        "dimensions": case.get("dimensions") or [],
    }
    filters = case.get("filters") or {}
    if filters:
        for key in ("tenant_id", "doc_type", "department", "business_domain", "tags", "include_public"):
            if key in filters:
                payload[key] = filters[key]
    return payload


def run_case(base_url: str, case: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    started = time.perf_counter()
    payload = build_payload(case)
    response = requests.post(
        f"{base_url.rstrip('/')}/api/compliance/review-text",
        json=payload,
        timeout=timeout,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.raise_for_status()
    data = response.json()

    # 评估准则
    summary_text = data.get("summary", "")
    findings = data.get("findings", [])
    dimensions_reviewed = data.get("dimensions_reviewed", [])

    # 各维度文本聚合
    findings_text = " ".join(
        f"{f.get('title', '')} {f.get('description', '')} {f.get('recommendation', '')}"
        for f in findings
    )

    expected_dimensions = case.get("expected_dimensions", [])
    expected_keywords = case.get("expected_keywords", [])
    expected_min = case.get("expected_findings_min", 0)

    dim_hit = True if not expected_dimensions else all(
        d in dimensions_reviewed for d in expected_dimensions
    )
    keyword_hit = True if not expected_keywords else contains_any(
        findings_text, expected_keywords
    )
    count_hit = len(findings) >= expected_min
    passed = bool(data.get("success")) and dim_hit and keyword_hit and count_hit

    return {
        "id": case["id"],
        "contract_name": case.get("contract_name", ""),
        "passed": passed,
        "success": bool(data.get("success")),
        "dimensions_hit": dim_hit,
        "keyword_hit": keyword_hit,
        "findings_count_hit": count_hit,
        "findings_count": len(findings),
        "expected_findings_min": expected_min,
        "latency_ms": latency_ms,
        "expected_dimensions": expected_dimensions,
        "expected_keywords": expected_keywords,
        "dimensions_reviewed": dimensions_reviewed,
        "overall_risk_level": data.get("overall_risk_level", ""),
        "missing_clauses_count": len(data.get("missing_clauses", [])),
        "summary_preview": summary_text[:300],
        "findings_preview": [
            {
                "title": f.get("title"),
                "severity": f.get("severity"),
                "dimension": f.get("dimension"),
            }
            for f in findings[:5]
        ],
    }


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"total": 0, "pass_rate": 0}
    return {
        "total": total,
        "passed": sum(1 for item in results if item["passed"]),
        "pass_rate": round(sum(1 for item in results if item["passed"]) / total, 4),
        "dimensions_hit_rate": round(sum(1 for item in results if item["dimensions_hit"]) / total, 4),
        "keyword_hit_rate": round(sum(1 for item in results if item["keyword_hit"]) / total, 4),
        "findings_count_hit_rate": round(sum(1 for item in results if item["findings_count_hit"]) / total, 4),
        "avg_latency_ms": round(sum(item["latency_ms"] for item in results) / total, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run compliance review eval cases.")
    parser.add_argument("--base-url", default=os.environ.get("RAG_BASE_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    questions_path = Path(args.questions)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    session_prefix = datetime.now().strftime("compliance_eval_%Y%m%d_%H%M%S")

    cases = load_questions(questions_path)
    results = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Testing: {case['id']} - {case.get('contract_name', '')}")
        try:
            result = run_case(args.base_url, case, args.timeout)
        except Exception as exc:
            result = {
                "id": case.get("id"),
                "contract_name": case.get("contract_name", ""),
                "passed": False,
                "error": str(exc),
            }
        results.append(result)
        status = "PASS" if result.get("passed") else "FAIL"
        findings_count = result.get("findings_count", "?")
        print(f"  [{status}] findings={findings_count}, risk={result.get('overall_risk_level', 'N/A')}, latency={result.get('latency_ms', '?')}ms")

    report = {
        "created_at": datetime.now().isoformat(),
        "base_url": args.base_url,
        "questions": str(questions_path),
        "summary": summarize(results),
        "results": results,
    }
    report_path = report_dir / f"compliance_report_{session_prefix}.json"
    latest_path = report_dir / "compliance_latest.json"
    report_text = json.dumps(report, ensure_ascii=False, indent=2)
    report_path.write_text(report_text, encoding="utf-8")
    latest_path.write_text(report_text, encoding="utf-8")
    print("\n" + "=" * 50)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    return 0 if report["summary"].get("passed", 0) == report["summary"].get("total", 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())


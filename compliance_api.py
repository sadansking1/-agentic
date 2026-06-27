"""合规审查 API Router。

提供合同上传审查、文本审查、维度查询和历史报告接口。
所有文档管理类端点需要管理员 token。
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

import config_data as config
from compliance_review import (
    REVIEW_DIMENSIONS,
    RISK_LABELS,
    SEVERITY_LEVELS,
    ComplianceReviewResult,
    ComplianceReviewService,
    RiskFinding,
)
from file_parser import FileParser

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/compliance", tags=["compliance"])

# ---------------------------------------------------------------------------
# Pydantic 模型
# ---------------------------------------------------------------------------


class ComplianceReviewTextRequest(BaseModel):
    """文本审查请求（JSON 方式）。"""

    contract_text: str = Field(..., min_length=1, description="合同全文")
    contract_name: str = Field("", description="合同名称")
    dimensions: List[str] = Field(
        default_factory=lambda: list(REVIEW_DIMENSIONS.keys()),
        description="审查维度 key 列表",
    )
    tenant_id: str = Field("public")
    doc_type: str = Field("compliance_standard")
    department: Optional[str] = Field(None)
    business_domain: Optional[str] = Field(None)
    tags: List[str] = Field(default_factory=list)
    include_public: bool = Field(True)
    token: Optional[str] = Field(None)


class RiskFindingResponse(BaseModel):
    dimension: str
    dimension_label: str
    severity: str
    severity_label: str
    title: str
    description: str
    contract_clause: str
    standard_reference: str
    source_citation: str
    recommendation: str


class ComplianceReviewResponse(BaseModel):
    success: bool = True
    review_id: str = ""
    message: str = ""
    contract_name: str = ""
    dimensions_reviewed: List[str] = Field(default_factory=list)
    overall_risk_level: str = "pass"
    overall_risk_label: str = "通过"
    findings: List[RiskFindingResponse] = Field(default_factory=list)
    missing_clauses: List[str] = Field(default_factory=list)
    summary: str = ""
    contract_metadata: Dict[str, Any] = Field(default_factory=dict)
    sources: List[dict] = Field(default_factory=list)
    agent_info: Dict[str, Any] = Field(default_factory=dict)


class DimensionsResponse(BaseModel):
    dimensions: List[Dict[str, str]]


class ComplianceFollowupRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=800)
    review_id: Optional[str] = Field(None)
    report: Optional[Dict[str, Any]] = Field(None)
    token: Optional[str] = Field(None)


class ComplianceFollowupResponse(BaseModel):
    success: bool = True
    answer: str = ""
    sources: List[dict] = Field(default_factory=list)
    message: str = ""


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _get_services():
    """Load core services lazily and return a product-friendly error if unavailable."""
    from api import init_services as api_init_services

    try:
        return api_init_services()
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Compliance service unavailable: {str(e)}")
        raise HTTPException(
            status_code=503,
            detail="AI service is not ready. Please start Ollama/embedding service or configure the required API keys.",
        )


def _require_admin(request: Request, token: Optional[str] = None):
    """延迟导入避免循环引用。"""
    from api import require_admin_request

    return require_admin_request(request, token)


def _build_sources_from_docs(docs: List) -> List[dict]:
    """复用 api.py 的 build_sources 逻辑。"""
    from api import build_sources

    return build_sources(docs)


def _build_retrieval_filters(
    tenant_id: str = "public",
    department: Optional[str] = None,
    doc_type: Optional[str] = None,
    business_domain: Optional[str] = None,
    tags: List[str] = None,
    include_public: bool = True,
    user_access_level: str = "public",
) -> Dict[str, Any]:
    return {
        "tenant_id": tenant_id or "public",
        "department": department,
        "doc_type": doc_type or "compliance_standard",
        "business_domain": business_domain,
        "tags": tags or [],
        "user_roles": [],
        "user_access_level": user_access_level or "public",
        "include_public": include_public,
        "status": "active",
    }



def _validate_review_id(review_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}", review_id or ""):
        raise HTTPException(status_code=400, detail="Invalid report id")
    return review_id


def _validate_upload_file(file: UploadFile, content: bytes):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in config.compliance_allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"????????????: {', '.join(sorted(config.compliance_allowed_extensions))}",
        )
    if len(content) > config.compliance_max_upload_bytes:
        max_mb = round(config.compliance_max_upload_bytes / 1024 / 1024, 1)
        raise HTTPException(status_code=413, detail=f"File is too large. Maximum size is {max_mb} MB")


def _load_saved_report(review_id: str) -> Dict[str, Any]:
    safe_id = _validate_review_id(review_id)
    report_path = os.path.join(config.compliance_report_dir, f"{safe_id}.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="Report not found")
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_report(review_id: str, result: ComplianceReviewResult):
    """将审查报告持久化到磁盘。"""
    try:
        review_id = _validate_review_id(review_id)
        report_path = os.path.join(config.compliance_report_dir, f"{review_id}.json")
        data = {
            "review_id": review_id,
            "contract_name": result.contract_name,
            "dimensions_reviewed": result.dimensions_reviewed,
            "overall_risk_level": result.overall_risk_level,
            "overall_risk_label": RISK_LABELS.get(result.overall_risk_level, result.overall_risk_level),
            "findings": [f.to_dict() for f in result.findings],
            "missing_clauses": result.missing_clauses,
            "summary": result.summary,
            "contract_metadata": result.contract_metadata,
            "agent_info": result.agent_info,
            "sources": _build_sources_from_docs(result.sources),
            "created_at": datetime.now().isoformat(),
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"报告已保存: {review_id}")
    except Exception as e:
        logger.warning(f"保存报告失败: {str(e)}")


def _make_response(result: ComplianceReviewResult, review_id: str = "") -> ComplianceReviewResponse:
    """将 ComplianceReviewResult 转换为 API 响应模型。"""
    finding_responses = []
    for f in result.findings:
        dim_label = REVIEW_DIMENSIONS.get(f.dimension, {}).get("label", f.dimension)
        finding_responses.append(
            RiskFindingResponse(
                dimension=f.dimension,
                dimension_label=dim_label,
                severity=f.severity,
                severity_label=RISK_LABELS.get(f.severity, f.severity),
                title=f.title,
                description=f.description,
                contract_clause=f.contract_clause,
                standard_reference=f.standard_reference,
                source_citation=f.source_citation,
                recommendation=f.recommendation,
            )
        )

    sources = _build_sources_from_docs(result.sources)

    return ComplianceReviewResponse(
        success=True,
        review_id=review_id,
        message="审查完成",
        contract_name=result.contract_name,
        dimensions_reviewed=result.dimensions_reviewed,
        overall_risk_level=result.overall_risk_level,
        overall_risk_label=RISK_LABELS.get(result.overall_risk_level, result.overall_risk_level),
        findings=finding_responses,
        missing_clauses=result.missing_clauses,
        summary=result.summary,
        contract_metadata=result.contract_metadata,
        sources=sources,
        agent_info=result.agent_info,
    )


# ---------------------------------------------------------------------------
# 端点
# ---------------------------------------------------------------------------


@router.get("/dimensions", response_model=DimensionsResponse)
async def get_dimensions():
    """返回可用的审查维度列表。"""
    dims = []
    for key, info in REVIEW_DIMENSIONS.items():
        dims.append(
            {
                "key": key,
                "label": info["label"],
                "description": info["description"],
            }
        )
    return DimensionsResponse(dimensions=dims)


@router.post("/review", response_model=ComplianceReviewResponse)
async def review_file(
    request: Request,
    file: UploadFile = File(...),
    dimensions: Optional[str] = Form(None),
    token: Optional[str] = Form(None),
    tenant_id: str = Form("public"),
    department: str = Form("general"),
    doc_type: str = Form("compliance_standard"),
    business_domain: str = Form("general"),
    tags: Optional[str] = Form(None),
    include_public: bool = Form(True),
):
    """上传合同文件进行合规审查。

    待审合同只用于本次审查，不作为知识库标准入库，因此默认不要求管理员 token。
    支持 TXT、PDF、DOCX、MD 格式。
    """
    try:
        vector_store, llm, _ = _get_services()

        # 解析文件
        if not FileParser.is_supported(file.filename):
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型，请上传: {', '.join(FileParser.SUPPORTED_EXTENSIONS)}",
            )

        content = await file.read()
        _validate_upload_file(file, content)
        text, is_duplicate, md5_hex = FileParser.parse_and_check(content, file.filename)

        if not text:
            raise HTTPException(status_code=400, detail="无法解析文件内容，可能是空文件或格式不支持")

        if is_duplicate:
            logger.info(f"文件已存在于知识库中: {file.filename}（仅执行审查，不入库）")

        # 解析审查维度
        dim_keys = None
        if dimensions:
            dim_keys = [d.strip() for d in re.split(r"[,，\s]+", dimensions) if d.strip()]
            dim_keys = [d for d in dim_keys if d in REVIEW_DIMENSIONS]

        # 解析标签
        tag_list = []
        if tags:
            tag_list = [t.strip() for t in re.split(r"[,，\s]+", tags) if t.strip()]

        filters = _build_retrieval_filters(
            tenant_id=tenant_id,
            department=department,
            doc_type=doc_type,
            business_domain=business_domain,
            tags=tag_list,
            include_public=include_public,
        )

        # 执行审查
        contract_name = file.filename or "未命名合同"
        service = ComplianceReviewService(vector_store, llm)
        result = service.review(text, contract_name, dimensions=dim_keys, retrieval_filters=filters)

        # 保存报告
        review_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename or 'contract')[:60]}"
        _save_report(review_id, result)

        response = _make_response(result, review_id)
        response.message = f"审查完成，共审查 {len(result.dimensions_reviewed)} 个维度"
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文件审查失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"审查失败: {str(e)}")


@router.post("/review-text", response_model=ComplianceReviewResponse)
async def review_text(request: Request, body: ComplianceReviewTextRequest):
    """通过 JSON 文本进行合规审查（无需上传文件）。"""
    try:
        if config.compliance_require_admin_for_text_review:
            _require_admin(request, body.token)
        vector_store, llm, _ = _get_services()

        if not body.contract_text.strip():
            raise HTTPException(status_code=400, detail="合同文本不能为空")

        filters = _build_retrieval_filters(
            tenant_id=body.tenant_id,
            department=body.department,
            doc_type=body.doc_type,
            business_domain=body.business_domain,
            tags=body.tags,
            include_public=body.include_public,
        )

        service = ComplianceReviewService(vector_store, llm)
        result = service.review(
            body.contract_text,
            body.contract_name or "API提交合同",
            dimensions=body.dimensions if body.dimensions else None,
            retrieval_filters=filters,
        )

        # 保存报告
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", body.contract_name or "api_contract")[:60]
        review_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}"
        _save_report(review_id, result)

        response = _make_response(result, review_id)
        response.message = f"审查完成，共审查 {len(result.dimensions_reviewed)} 个维度"
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文本审查失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"审查失败: {str(e)}")


@router.post("/followup", response_model=ComplianceFollowupResponse)
async def followup_review(request: Request, body: ComplianceFollowupRequest):
    """Answer follow-up questions based on a saved compliance report."""
    try:
        _require_admin(request, body.token)
        _, llm, _ = _get_services()

        report = body.report or {}
        if body.review_id:
            report = _load_saved_report(body.review_id)
        if not report:
            raise HTTPException(status_code=400, detail="Please provide report or review_id")

        compact_report = {
            "contract_name": report.get("contract_name", ""),
            "overall_risk_level": report.get("overall_risk_level", ""),
            "summary": report.get("summary", ""),
            "findings": report.get("findings", [])[:8],
            "missing_clauses": report.get("missing_clauses", [])[:8],
        }
        report_text = json.dumps(compact_report, ensure_ascii=False)[: config.compliance_followup_max_chars]
        prompt = f"""You are an enterprise contract compliance review assistant.
Answer the user in Simplified Chinese based on the following review report.
Rules:
1. Use only the report content and general contract review knowledge. Do not invent facts.
2. If the user asks to rewrite a clause, provide directly usable Chinese replacement wording.
3. For legal judgment, remind the user that human legal review is required and this is not formal legal advice.
4. Keep the answer professional, clear, and actionable.

[Review report]
{report_text}

[User question]
{body.question}
"""
        answer = str(llm.invoke(prompt)).strip()
        return ComplianceFollowupResponse(success=True, answer=answer)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Report follow-up failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/report/{review_id}")
async def get_report(request: Request, review_id: str, token: Optional[str] = None):
    """获取历史审查报告。"""
    try:
        _require_admin(request, token)
        review_id = _validate_review_id(review_id)
        report_path = os.path.join(config.compliance_report_dir, f"{review_id}.json")

        if not os.path.exists(report_path):
            raise HTTPException(status_code=404, detail="报告不存在")

        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        return {"success": True, "report": report}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取报告失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/reports")
async def list_reports(request: Request, token: Optional[str] = None):
    """列出所有历史审查报告。"""
    try:
        _require_admin(request, token)

        reports = []
        if os.path.exists(config.compliance_report_dir):
            for filename in sorted(os.listdir(config.compliance_report_dir), reverse=True):
                if not filename.endswith(".json"):
                    continue
                filepath = os.path.join(config.compliance_report_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    reports.append(
                        {
                            "review_id": data.get("review_id", filename.replace(".json", "")),
                            "contract_name": data.get("contract_name", ""),
                            "overall_risk_level": data.get("overall_risk_level", ""),
                            "overall_risk_label": data.get("overall_risk_label", ""),
                            "findings_count": len(data.get("findings", [])),
                            "dimensions_reviewed": data.get("dimensions_reviewed", []),
                            "created_at": data.get("created_at", ""),
                        }
                    )
                except Exception:
                    continue

        return {"success": True, "reports": reports[: config.compliance_max_saved_reports]}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"列出报告失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/report/{review_id}")
async def delete_report(request: Request, review_id: str, token: Optional[str] = None):
    """删除指定的审查报告。"""
    try:
        _require_admin(request, token)
        review_id = _validate_review_id(review_id)
        report_path = os.path.join(config.compliance_report_dir, f"{review_id}.json")

        if not os.path.exists(report_path):
            raise HTTPException(status_code=404, detail="报告不存在")

        os.remove(report_path)
        return {"success": True, "message": "报告已删除"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除报告失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

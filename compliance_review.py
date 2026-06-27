"""合规审查服务 — 合同/文档多维度合规审查。

继承 AgenticRAGService，复用其 JSON 解析、source 格式化、检索工具等基础设施。
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document

import config_data as config
from agentic_rag import AgenticRAGService, AgenticRAGResult, KnowledgeBaseSearchTool
from vector_stores import VectorStoreService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------


@dataclass
class RiskFinding:
    """单条合规风险发现。"""

    dimension: str
    severity: str  # critical | high | medium | low
    title: str
    description: str
    contract_clause: str
    standard_reference: str
    source_citation: str  # 如 "source 3"
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension": self.dimension,
            "severity": self.severity,
            "title": self.title,
            "description": self.description,
            "contract_clause": self.contract_clause,
            "standard_reference": self.standard_reference,
            "source_citation": self.source_citation,
            "recommendation": self.recommendation,
        }


@dataclass
class ComplianceReviewResult:
    """合规审查完整结果。"""

    contract_name: str
    dimensions_reviewed: List[str] = field(default_factory=list)
    overall_risk_level: str = "pass"  # critical | high | medium | low | pass
    findings: List[RiskFinding] = field(default_factory=list)
    missing_clauses: List[str] = field(default_factory=list)
    summary: str = ""
    contract_metadata: Dict[str, Any] = field(default_factory=dict)
    sources: List[Document] = field(default_factory=list)
    agent_info: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 审查维度定义
# ---------------------------------------------------------------------------

REVIEW_DIMENSIONS: Dict[str, Dict[str, str]] = {
    "breach": {
        "label": "违约责任",
        "description": "审查违约金、赔偿上限、合同终止条件、免责条款等",
        "search_query": "违约责任 违约金 赔偿上限 合同终止 免责条款 违约认定 损失计算 解除条件",
    },
    "ip": {
        "label": "知识产权",
        "description": "审查知识产权归属、授权范围、侵权责任、保密期限等",
        "search_query": "知识产权归属 授权范围 侵权责任 专利权 著作权 商标权 技术成果归属",
    },
    "confidentiality": {
        "label": "保密条款",
        "description": "审查保密信息定义、保密期限、保密义务范围、例外情形等",
        "search_query": "保密条款 保密信息 保密期限 保密义务 保密例外 泄密赔偿 竞业限制",
    },
    "payment": {
        "label": "付款条款",
        "description": "审查付款方式、付款节点、发票要求、逾期罚则等",
        "search_query": "付款条款 付款方式 付款节点 发票要求 逾期付款 付款条件 验收标准 价格条款",
    },
    "regulatory": {
        "label": "合规风险",
        "description": "审查法律法规合规性、数据保护、行业准入、进出口管制等",
        "search_query": "法律法规 数据保护 个人信息 行业准入 进出口管制 反腐败 反洗钱 GDPR 合规要求",
    },
    "dispute": {
        "label": "争议解决",
        "description": "审查争议解决方式、管辖法院、仲裁条款、适用法律等",
        "search_query": "争议解决 管辖法院 仲裁条款 适用法律 诉讼时效 调解 法律适用 管辖地",
    },
}

SEVERITY_LEVELS = {"critical": 4, "high": 3, "medium": 2, "low": 1}

RISK_LABELS: Dict[str, str] = {
    "critical": "紧急",
    "high": "高",
    "medium": "中",
    "low": "低",
    "pass": "通过",
}


# ---------------------------------------------------------------------------
# 核心服务
# ---------------------------------------------------------------------------


class ComplianceReviewService(AgenticRAGService):
    """多维度合同合规审查服务。

    继承 AgenticRAGService 复用 _invoke_json / _parse_json_object /
    _format_sources / _truncate_text 以及 search_tool。
    """

    def __init__(self, vector_store: VectorStoreService, llm):
        super().__init__(vector_store, llm)
        self._all_standards_cache: Dict[str, List[Document]] = {}

    # ---- 主入口 -----------------------------------------------------------

    def review(
        self,
        contract_text: str,
        contract_name: str = "",
        dimensions: Optional[List[str]] = None,
        retrieval_filters: Optional[Dict[str, Any]] = None,
    ) -> ComplianceReviewResult:
        """执行多维度合规审查。

        Args:
            contract_text: 合同全文。
            contract_name: 合同名称（用于报告展示）。
            dimensions: 需要审查的维度 key 列表，None 表示全选。
            retrieval_filters: 检索过滤器（tenant_id 等）。

        Returns:
            ComplianceReviewResult
        """
        retrieval_filters = retrieval_filters or {}
        if not contract_name:
            contract_name = "未命名合同"

        # 截断过长合同文本
        if len(contract_text) > config.compliance_max_contract_chars:
            contract_text = contract_text[: config.compliance_max_contract_chars]
            logger.warning(f"合同文本已截断至 {config.compliance_max_contract_chars} 字符")

        # 确定审查维度
        if dimensions is None:
            dimensions = list(REVIEW_DIMENSIONS.keys())
        dimensions = [d for d in dimensions if d in REVIEW_DIMENSIONS]
        if not dimensions:
            dimensions = list(REVIEW_DIMENSIONS.keys())

        agent_info: Dict[str, Any] = {
            "contract_name": contract_name,
            "dimensions_requested": dimensions,
            "findings_by_dimension": {},
            "verification_stats": {},
            "review_started_at": datetime.now().isoformat(),
        }

        # 1. 提取合同元数据
        contract_metadata = self._extract_contract_metadata(contract_text)
        agent_info["contract_metadata"] = contract_metadata
        logger.info(f"合同元数据提取完成: {contract_metadata.get('contract_type', '未知类型')}")

        # 2. 逐维度审查
        all_findings: List[RiskFinding] = []
        all_standards: Dict[str, List[Document]] = {}

        for dim_key in dimensions:
            dim_label = REVIEW_DIMENSIONS[dim_key]["label"]
            logger.info(f"开始审查维度: {dim_label}")

            # 2a. 检索知识库标准
            standards = self._retrieve_standards(dim_key, contract_text, retrieval_filters)
            all_standards[dim_key] = standards
            logger.info(f"  维度 {dim_label} 检索到 {len(standards)} 篇标准文档")

            if not standards:
                agent_info["findings_by_dimension"][dim_key] = {
                    "label": dim_label,
                    "findings_count": 0,
                    "standards_count": 0,
                    "skipped": True,
                    "reason": "知识库中缺少该维度相关标准，无法进行审查",
                }
                continue

            # 2b. 审查该维度
            findings = self._review_dimension(dim_key, contract_text, contract_metadata, standards)
            logger.info(f"  维度 {dim_label} 发现 {len(findings)} 个风险点")

            # 2c. 校验每条发现
            verified_findings: List[RiskFinding] = []
            for finding in findings:
                verification = self._verify_finding(finding, standards)
                if verification.get("supported", False):
                    verified_findings.append(finding)
                else:
                    logger.warning(
                        f"  发现 '{finding.title}' 校验未通过，已移除: {verification.get('reason', '')}"
                    )

            agent_info["findings_by_dimension"][dim_key] = {
                "label": dim_label,
                "findings_count": len(verified_findings),
                "standards_count": len(standards),
                "skipped": False,
            }
            all_findings.extend(verified_findings)

        # 3. 缺失条款检查
        all_standards_flat: List[Document] = []
        for docs in all_standards.values():
            all_standards_flat.extend(docs)
        missing_clauses = self._generate_missing_clauses_check(contract_text, all_standards_flat)
        logger.info(f"缺失条款: {len(missing_clauses)} 项")

        # 4. 汇总风险等级
        overall_risk = self._aggregate_risks(all_findings)

        # 5. 生成总结报告
        summary = self._generate_report(
            contract_name, contract_metadata, all_findings, missing_clauses, overall_risk, dimensions
        )

        # 汇总 sources
        seen_keys = set()
        deduped_sources: List[Document] = []
        for dim_docs in all_standards.values():
            for doc in dim_docs:
                key = KnowledgeBaseSearchTool._candidate_key(doc) if hasattr(KnowledgeBaseSearchTool, '_candidate_key') else doc.page_content[:100]
                # Use a simple key for deduplication
                meta = doc.metadata or {}
                key = f"{meta.get('source', '')}|{meta.get('chunk_id', '')}|{doc.page_content[:80]}"
                if key not in seen_keys:
                    seen_keys.add(key)
                    deduped_sources.append(doc)

        agent_info["verification_stats"] = {
            "total_findings": len(all_findings),
            "missing_clauses_count": len(missing_clauses),
            "overall_risk": overall_risk,
            "review_completed_at": datetime.now().isoformat(),
        }

        return ComplianceReviewResult(
            contract_name=contract_name,
            dimensions_reviewed=dimensions,
            overall_risk_level=overall_risk,
            findings=all_findings,
            missing_clauses=missing_clauses,
            summary=summary,
            contract_metadata=contract_metadata,
            sources=deduped_sources,
            agent_info=agent_info,
        )

    # ---- 各节点方法 --------------------------------------------------------

    def _extract_contract_metadata(self, contract_text: str) -> Dict[str, Any]:
        """提取合同结构化元数据。"""
        prompt = f"""你是合同审查系统的元数据提取节点。请从以下合同中提取结构化元数据。

只输出 JSON，不要输出解释文字：
{{
  "contract_type": "合同类型（如：采购合同、服务协议、NDA、劳动合同等）",
  "parties": ["甲方名称", "乙方名称"],
  "effective_date": "生效日期或空字符串",
  "expiry_date": "到期日期或空字符串",
  "governing_law": "适用法律/管辖地",
  "contract_value": "合同金额或空字符串",
  "language": "合同语言",
  "summary": "合同一句话概述（50字以内）"
}}

【合同内容】
{contract_text[:8000]}
"""
        return self._invoke_json(
            prompt,
            {
                "contract_type": "未知",
                "parties": [],
                "effective_date": "",
                "expiry_date": "",
                "governing_law": "",
                "contract_value": "",
                "language": "zh-CN",
                "summary": "",
            },
        )

    def _retrieve_standards(
        self, dim_key: str, contract_text: str, filters: Dict[str, Any]
    ) -> List[Document]:
        """为指定维度检索知识库合规标准，并缓存结果。"""
        if dim_key in self._all_standards_cache:
            return self._all_standards_cache[dim_key]

        dim_info = REVIEW_DIMENSIONS.get(dim_key, {})
        search_query = dim_info.get("search_query", dim_key)

        # 结合合同元数据优化检索 query
        if len(contract_text) > 200:
            enhanced_query = f"{search_query} 合同审查 标准条款"
        else:
            enhanced_query = search_query

        # 临时调整检索参数以获取更多候选
        orig_candidate_k = config.retrieval_candidate_k
        orig_threshold = config.retrieval_score_threshold
        orig_top_k = config.rerank_top_k
        try:
            config.retrieval_candidate_k = config.compliance_review_retrieval_k
            config.retrieval_score_threshold = config.compliance_review_score_threshold
            config.rerank_top_k = config.compliance_review_retrieval_k
            docs = self.search_tool.run(enhanced_query, filters)
        finally:
            config.retrieval_candidate_k = orig_candidate_k
            config.retrieval_score_threshold = orig_threshold
            config.rerank_top_k = orig_top_k

        self._all_standards_cache[dim_key] = docs
        return docs

    def _review_dimension(
        self,
        dim_key: str,
        contract_text: str,
        contract_metadata: Dict[str, Any],
        standards: List[Document],
    ) -> List[RiskFinding]:
        """对指定维度进行 LLM 审查，返回该维度的发现列表。"""
        dim_info = REVIEW_DIMENSIONS.get(dim_key, {})
        dim_label = dim_info.get("label", dim_key)

        standards_text = self._format_sources(standards, max_chars=config.compliance_context_standards_max_chars)

        prompt = f"""你是合同合规审查专家。请针对"{dim_label}"维度，比较以下合同内容与知识库标准，识别风险、偏差和缺失。

审查标准（来源：知识库）：
{standards_text}

合同类型：{contract_metadata.get('contract_type', '未知')}
合同概述：{contract_metadata.get('summary', '未提取')}

合同内容：
{contract_text[:8000]}

请严格基于上述标准进行评估。对每条发现：
1. 指明合同中具体哪条条款存在问题（引用原文关键句）
2. 指明知识库标准中对应的要求（引用来源编号和原文关键句）
3. 评估严重程度：critical（重大合规风险/可能无效）、high（明显不利条款）、medium（需关注）、low（建议优化）
4. 给出具体、可操作的整改建议

最多输出 {config.compliance_max_findings_per_dimension} 条发现。如果没有发现问题，输出空数组。

只输出 JSON 数组，不要输出其他文字：
[
  {{
    "severity": "critical|high|medium|low",
    "title": "问题标题（中文，15字以内）",
    "description": "详细描述问题（50-150字）",
    "contract_clause": "合同中对应条款的关键句（原文引用）",
    "standard_reference": "知识库标准中的要求描述及原文关键句",
    "source_citation": "对应 sources 中的编号，如 source 1",
    "recommendation": "具体修改建议（30-100字）"
  }}
]
"""
        raw_findings = self._invoke_json(prompt, [])
        if not isinstance(raw_findings, list):
            raw_findings = []

        findings: List[RiskFinding] = []
        for item in raw_findings[: config.compliance_max_findings_per_dimension]:
            try:
                severity = str(item.get("severity", "medium")).lower()
                if severity not in SEVERITY_LEVELS:
                    severity = "medium"

                findings.append(
                    RiskFinding(
                        dimension=dim_key,
                        severity=severity,
                        title=str(item.get("title", ""))[:30],
                        description=str(item.get("description", ""))[:300],
                        contract_clause=str(item.get("contract_clause", ""))[:500],
                        standard_reference=str(item.get("standard_reference", ""))[:500],
                        source_citation=str(item.get("source_citation", ""))[:50],
                        recommendation=str(item.get("recommendation", ""))[:300],
                    )
                )
            except Exception as e:
                logger.warning(f"解析审查发现失败: {str(e)}")
                continue

        return findings

    def _verify_finding(
        self, finding: RiskFinding, standards: List[Document]
    ) -> Dict[str, Any]:
        """校验单条审查发现是否能被 sources 支撑。

        与 AgenticRAGService._verify_answer 模式一致。
        """
        if not standards:
            return {"supported": False, "reason": "无标准文档可供校验"}

        prompt = f"""你是审查发现校验节点。请判断以下审查发现中的标准引用是否被 sources 支撑。

判断标准：
1. 如果发现中引用的标准要求确实能从 sources 中找到内容支撑，supported=true。
2. 如果发现中的标准引用在 sources 中没有依据或严重曲解原意，supported=false。
3. 只输出 JSON，不要输出解释文字。

JSON 格式：
{{"supported": true, "reason": "简短原因（中文）"}}

【审查发现】
维度：{REVIEW_DIMENSIONS.get(finding.dimension, {}).get('label', finding.dimension)}
标题：{finding.title}
描述：{finding.description}
合同条款：{finding.contract_clause}
标准引用：{finding.standard_reference}
来源编号：{finding.source_citation}

【sources】
{self._format_sources(standards, max_chars=config.context_verify_max_chars)}
"""
        return self._invoke_json(
            prompt,
            {"supported": bool(standards), "reason": "校验失败，按标准文档存在处理"},
        )

    def _generate_missing_clauses_check(
        self, contract_text: str, standards: List[Document]
    ) -> List[str]:
        """检查合同中缺少的知识库标准条款。"""
        if not standards:
            return []

        standards_summary = self._format_sources(standards, max_chars=2000)

        prompt = f"""你是合同完整性审查专家。请根据知识库标准，检查以下合同缺少哪些标准条款。

知识库标准中包含的典型条款（参考）：
{standards_summary}

合同内容：
{contract_text[:5000]}

请列出合同中明显缺失的重要条款（如知识库标准中推荐但合同中未涉及的内容）。
只输出 JSON 字符串数组，每个元素是一句简短描述（20字以内），不要输出其他文字：
["缺失条款描述1", "缺失条款描述2"]

如果没有明显缺失的关键条款，输出空数组 []。
"""
        result = self._invoke_json(prompt, [])
        if isinstance(result, list):
            return [str(item)[:100] for item in result[:10] if str(item).strip()]
        return []

    def _aggregate_risks(self, findings: List[RiskFinding]) -> str:
        """根据发现的严重程度汇总整体风险等级。"""
        if not findings:
            return "pass"

        max_severity = 0
        for finding in findings:
            level = SEVERITY_LEVELS.get(finding.severity, 0)
            if level > max_severity:
                max_severity = level

        for key, level in SEVERITY_LEVELS.items():
            if level == max_severity:
                return key
        return "medium"

    def _generate_report(
        self,
        contract_name: str,
        contract_metadata: Dict[str, Any],
        findings: List[RiskFinding],
        missing_clauses: List[str],
        overall_risk: str,
        dimensions: List[str],
    ) -> str:
        """生成合规审查总结报告。"""
        if not findings and not missing_clauses:
            return (
                f"经审查，合同「{contract_name}」在所选维度内未发现明显合规风险。"
                f"建议定期更新知识库标准以保持审查质量。"
            )

        dim_labels = [REVIEW_DIMENSIONS.get(d, {}).get("label", d) for d in dimensions]

        findings_summary_parts = []
        for f in findings[:10]:
            findings_summary_parts.append(
                f"  [{RISK_LABELS.get(f.severity, f.severity)}] "
                f"({REVIEW_DIMENSIONS.get(f.dimension, {}).get('label', f.dimension)}) "
                f"{f.title}"
            )
        findings_text = "\n".join(findings_summary_parts) if findings_summary_parts else "无"

        missing_text = "\n".join(f"  · {c}" for c in missing_clauses[:8]) if missing_clauses else "无"

        prompt = f"""你是合规审查报告生成专家。请基于以下审查结果生成一份专业、清晰的合规审查总结报告。

要求：
1. 概述合同基本信息和整体风险等级。
2. 按维度分类总结主要发现，突出高风险项。
3. 给出优先级排序的整改建议。
4. 报告应专业、清晰，长度不超过 600 字。
5. 开头必须包含免责声明："本报告由 AI 自动生成，不构成正式法律意见，具体法律判断请咨询专业律师。"

合同名称：{contract_name}
合同类型：{contract_metadata.get('contract_type', '未知')}
合同概述：{contract_metadata.get('summary', '未提取')}
审查维度：{', '.join(dim_labels)}
整体风险等级：{RISK_LABELS.get(overall_risk, overall_risk)}
发现问题数：{len(findings)} 条
缺失条款数：{len(missing_clauses)} 项

关键发现：
{findings_text}

缺失条款：
{missing_text}

请直接输出报告文本。
"""
        try:
            return str(self.llm.invoke(prompt)).strip()
        except Exception as e:
            logger.error(f"生成总结报告失败: {str(e)}")
            return f"审查完成。共发现 {len(findings)} 条风险，缺失 {len(missing_clauses)} 项条款。整体风险：{RISK_LABELS.get(overall_risk, overall_risk)}。"


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------


def test_compliance_review():
    """测试合规审查服务（需要 Ollama 运行）。"""
    print("=" * 60)
    print("测试合规审查服务")
    print("=" * 60)

    # 初始化服务
    print("\n[1/5] 初始化向量存储和 LLM...")
    try:
        vector_store = VectorStoreService()
        from service_factory import LLMFactory

        llm = LLMFactory.create_llm(config.llm_type)
        print("  服务初始化成功")
    except Exception as e:
        print(f"  服务初始化失败: {str(e)[:200]}")
        print("  请确认 Ollama 已启动且 API Key 已配置，跳过测试")
        return

    service = ComplianceReviewService(vector_store, llm)

    # 测试合同文本
    sample_contract = """
软件开发合同

甲方：某科技有限公司
乙方：某软件开发有限公司

第一条 项目内容
乙方为甲方开发企业管理系统，包括用户管理、订单管理、报表分析等模块。

第二条 交付时间
乙方应在合同生效后90个工作日内完成开发并交付。

第三条 合同金额
本项目总金额为人民币伍拾万元整（¥500,000）。

第四条 付款方式
合同签订后支付30%，验收合格后支付60%，质保期满后支付10%。

第五条 知识产权
项目完成后，所有源代码及文档的知识产权归甲方所有。

第六条 保密条款
双方应对合作过程中获知的对方商业秘密保密。

第七条 违约责任
任何一方违约应赔偿对方因此造成的直接损失。

第八条 争议解决
双方协商解决，协商不成的提交甲方所在地人民法院诉讼解决。

甲方签章：              乙方签章：
日期：2025年1月15日     日期：2025年1月15日
"""

    # 测试元数据提取
    print("\n[2/5] 测试合同元数据提取...")
    metadata = service._extract_contract_metadata(sample_contract)
    print(f"  合同类型: {metadata.get('contract_type', '未知')}")
    print(f"  签约方: {metadata.get('parties', [])}")
    print(f"  概述: {metadata.get('summary', '')[:80]}")

    # 测试维度列表
    print("\n[3/5] 测试审查维度...")
    test_dimensions = ["breach", "ip", "payment"]
    dim_labels = [REVIEW_DIMENSIONS[d]["label"] for d in test_dimensions if d in REVIEW_DIMENSIONS]
    print(f"  测试维度: {', '.join(dim_labels)}")
    print(f"  可用维度总数: {len(REVIEW_DIMENSIONS)}")

    # 测试检索
    print("\n[4/5] 测试标准检索...")
    for dim_key in test_dimensions:
        docs = service._retrieve_standards(dim_key, sample_contract, {})
        dim_label = REVIEW_DIMENSIONS[dim_key]["label"]
        print(f"  {dim_label}: 检索到 {len(docs)} 篇标准文档")

    # 测试完整审查
    print("\n[5/5] 测试完整审查流程...")
    result = service.review(sample_contract, "测试合同", dimensions=test_dimensions)

    print(f"  合同名称: {result.contract_name}")
    print(f"  审查维度: {result.dimensions_reviewed}")
    print(f"  整体风险: {RISK_LABELS.get(result.overall_risk_level, result.overall_risk_level)}")
    print(f"  发现数量: {len(result.findings)}")
    print(f"  缺失条款: {len(result.missing_clauses)}")

    if result.findings:
        print("\n  发现详情:")
        for f in result.findings[:3]:
            print(f"    [{f.severity}] ({REVIEW_DIMENSIONS.get(f.dimension, {}).get('label', f.dimension)}) {f.title}")
            print(f"      合同条款: {f.contract_clause[:80]}...")
            print(f"      标准引用: {f.standard_reference[:80]}...")
            print(f"      建议: {f.recommendation[:80]}...")

    if result.missing_clauses:
        print("\n  缺失条款:")
        for c in result.missing_clauses[:5]:
            print(f"    · {c}")

    print(f"\n  报告摘要:")
    print(f"  {result.summary[:300]}...")

    # 校验
    assert result.contract_name == "测试合同", "合同名称不匹配"
    assert result.overall_risk_level in SEVERITY_LEVELS or result.overall_risk_level == "pass", "风险等级异常"
    assert isinstance(result.findings, list), "findings 类型错误"
    assert isinstance(result.missing_clauses, list), "missing_clauses 类型错误"
    assert isinstance(result.summary, str) and len(result.summary) > 0, "报告摘要为空"

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    test_compliance_review()

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import xml.etree.ElementTree as ET


SRC = Path(r"C:\Users\Administrator\Desktop\agent_resume_rag_updated.docx")
BACKUP = Path(r"C:\Users\Administrator\Desktop\agent_resume_rag_updated_before_compliance.docx")

NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
ET.register_namespace("w", NS["w"])


NEW_LINES = {
    10: "AI合同合规审查助手  2026.02-2026.03",
    11: (
        "项目介绍：面向企业法务、采购与销售合同初审场景，基于 FastAPI + FAISS + "
        "LangChain/LangGraph 构建合同合规审查系统，支持合同上传/文本审查、标准库检索、"
        "多维度风险识别、证据来源追踪、报告历史与报告追问，提升合同初筛效率和审查结果可解释性。"
    ),
    12: (
        "技术栈：Python / FastAPI / LangChain / LangGraph / FAISS / DeepSeek API / "
        "Ollama / SentenceTransformers / JavaScript / Docker"
    ),
    13: "个人职责：",
    14: (
        "- 负责从0到1搭建合同审查链路，实现 PDF/DOCX/TXT/Markdown 合同解析、MD5 去重、"
        "结构化切分、Embedding 向量化、FAISS 标准库检索与审查报告生成闭环。"
    ),
    15: (
        "- 引入 Agentic RAG 与 LangGraph 编排流程，设计分维度审查节点，覆盖违约责任、付款条款、"
        "保密条款、知识产权、合规风险、争议解决等场景，实现标准检索、风险识别、缺失条款检查与结果校验。"
    ),
    16: (
        "- 优化合同场景检索与证据追踪，结合混合检索、Top-K 召回、相似度阈值过滤和 "
        "CrossEncoder rerank 重排返回高相关标准片段，并透出 source、chunk、vector_score、"
        "rerank_score 等元数据，保证风险结论可追溯。"
    ),
    17: (
        "- 设计产品级合同审查工作台和合规 API，支持上传审查、文本审查、报告历史、"
        "JSON/Markdown 导出、报告追问与条款改写，提高法务与业务协同效率。"
    ),
    18: (
        "- 强化系统安全性与可用性，增加管理员 Token 鉴权、上传大小/格式限制、报告 ID 白名单校验、"
        "模型服务降级提示及 Docker 部署配置，降低敏感合同数据泄露与异常访问风险。"
    ),
}

for offset in (30,):
    for idx in range(10, 19):
        NEW_LINES[idx + offset] = NEW_LINES[idx]


def paragraph_text(paragraph):
    return "".join(t.text or "" for t in paragraph.findall(".//w:t", NS))


def replace_paragraph_text(paragraph, text):
    text_nodes = paragraph.findall(".//w:t", NS)
    if not text_nodes:
        return
    text_nodes[0].text = text
    for node in text_nodes[1:]:
        node.text = ""


def main():
    if not BACKUP.exists():
        shutil.copy2(SRC, BACKUP)

    # Start from the original backup to avoid any previous encoding-damaged edit.
    shutil.copy2(BACKUP, SRC)

    with ZipFile(SRC, "r") as zin:
        files = {name: zin.read(name) for name in zin.namelist()}

    root = ET.fromstring(files["word/document.xml"])
    paragraphs = root.findall(".//w:p", NS)

    old_block = "".join(paragraph_text(paragraphs[idx]) for idx in range(10, 19))
    new_block = "".join(NEW_LINES[idx] for idx in range(10, 19))

    for paragraph in paragraphs:
        current = paragraph_text(paragraph)
        if old_block in current:
            replace_paragraph_text(paragraph, current.replace(old_block, new_block))

    for idx, text in NEW_LINES.items():
        replace_paragraph_text(paragraphs[idx], text)

    files["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    tmp = SRC.with_suffix(".tmp.docx")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)
    shutil.move(tmp, SRC)

    with ZipFile(SRC) as z:
        bad_file = z.testzip()
        updated_root = ET.fromstring(z.read("word/document.xml"))
    all_text = "".join(t.text or "" for t in updated_root.findall(".//w:t", NS))
    print(f"zip_bad={bad_file}")
    print(f"old_title_count={all_text.count('RAG智能客服系统')}")
    print(f"new_title_count={all_text.count('AI合同合规审查助手')}")
    print(f"has_followup={'报告追问' in all_text}")
    print(f"has_security={'管理员 Token 鉴权' in all_text}")


if __name__ == "__main__":
    main()

"""RAG智能客服系统 - FastAPI 主应用"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form, status
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from typing import List, Optional
import json
import logging
import os
import re
import threading
from datetime import datetime
import asyncio

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="RAG智能客服系统",
    description="基于FastAPI + FAISS + Ollama的智能客服系统",
    version="2.0.0"
)
ADMIN_COOKIE_NAME = "rag_admin_token"

# 导入服务
import config_data as config
from vector_stores import VectorStoreService
from service_factory import LLMFactory, EmbeddingFactory
from file_parser import FileParser
from document_chunker import split_document_text
from chat_history_manager import ChatHistoryManager
from agentic_rag import AgenticRAGService
try:
    from agent_graph import AgentGraphRAGService
except Exception as e:
    AgentGraphRAGService = None
    logger.warning(f"LangGraph 不可用，将使用 Agentic-lite 备用实现: {str(e)}")

# 导入合规审查路由
from compliance_api import router as compliance_router
app.include_router(compliance_router)

static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# 全局服务实例
vector_store = None
llm = None
history_manager = None
service_init_lock = threading.RLock()


@app.on_event("startup")
async def startup():
    """Warm up services without blocking the product shell."""
    logger.info("???????...")
    try:
        init_services()
        logger.info("???????")
    except Exception as e:
        logger.warning(f"??????????????: {str(e)}")


def init_services():
    """初始化服务"""
    global vector_store, llm, history_manager

    with service_init_lock:
        if vector_store is None:
            logger.info("初始化向量存储服务...")
            vector_store = VectorStoreService()

        if llm is None:
            logger.info(f"初始化LLM服务: {config.llm_type}...")
            llm = LLMFactory.create_llm(config.llm_type)

        if history_manager is None:
            logger.info("初始化对话历史管理器...")
            history_manager = ChatHistoryManager()

        return vector_store, llm, history_manager


# 请求模型
class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"
    use_history: bool = True
    tenant_id: Optional[str] = "public"
    department: Optional[str] = None
    doc_type: Optional[str] = None
    business_domain: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    user_roles: List[str] = Field(default_factory=list)
    user_access_level: Optional[str] = "public"
    include_public: bool = True
    status: Optional[str] = "active"


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict] = Field(default_factory=list)
    success: bool = True
    message: str = ""
    rewritten_query: Optional[str] = None
    knowledge_sufficient: bool = True
    retrieval_info: dict = Field(default_factory=dict)
    agent_info: dict = Field(default_factory=dict)


class StatsResponse(BaseModel):
    document_count: int
    model_name: str
    embedding_model: str
    faiss_index_path: str
    history_stats: dict


def build_sources(docs: List) -> List[dict]:
    sources = []
    for index, doc in enumerate(docs, start=1):
        metadata = dict(doc.metadata)
        sources.append({
            "source_id": f"source {index}",
            "content": doc.page_content[:300],
            "source": metadata.get("source", "未知"),
            "chunk_id": metadata.get("chunk_id"),
            "chunk_count": metadata.get("chunk_count"),
            "vector_score": metadata.get("vector_score"),
            "keyword_score": metadata.get("keyword_score"),
            "hybrid_score": metadata.get("hybrid_score"),
            "rerank_score": metadata.get("rerank_score"),
            "metadata": metadata
        })
    return sources


def parse_list_field(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
        return [item.strip() for item in re.split(r"[,，\s]+", value) if item.strip()]
    return [str(value).strip()]


def build_retrieval_filters(request: ChatRequest, trusted_security_context: bool = False) -> dict:
    if not trusted_security_context:
        return {
            "tenant_id": "public",
            "department": request.department,
            "doc_type": request.doc_type,
            "business_domain": request.business_domain,
            "tags": request.tags or [],
            "user_roles": [],
            "user_access_level": "public",
            "include_public": True,
            "status": request.status or "active",
        }
    return {
        "tenant_id": request.tenant_id or "public",
        "department": request.department,
        "doc_type": request.doc_type,
        "business_domain": request.business_domain,
        "tags": request.tags or [],
        "user_roles": request.user_roles or [],
        "user_access_level": request.user_access_level or "public",
        "include_public": request.include_public,
        "status": request.status or "active",
    }


def build_doc_id(file_name: str, md5_hex: str) -> str:
    base_name = os.path.splitext(os.path.basename(file_name))[0]
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", base_name).strip("_") or "document"
    return f"{safe_name}_{md5_hex[:12]}"


def is_admin_request(request: Request, token: Optional[str] = None) -> bool:
    auth_header = request.headers.get("Authorization", "")
    bearer_token = ""
    if auth_header.lower().startswith("bearer "):
        bearer_token = auth_header[7:].strip()
    supplied_token = (
        token
        or request.query_params.get("token")
        or request.headers.get("X-Admin-Token")
        or bearer_token
        or request.cookies.get(ADMIN_COOKIE_NAME)
    )
    return bool(config.admin_token) and supplied_token == config.admin_token


def require_admin_request(request: Request, token: Optional[str] = None):
    if not is_admin_request(request, token):
        raise HTTPException(status_code=403, detail="管理员 token 无效或缺失")


def is_trusted_security_context(request: Request) -> bool:
    return config.allow_client_security_context or is_admin_request(request)


# HTML模板（内嵌，无需外部文件）
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>智能客服工作台</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        :root {
            --bg: #07080a;
            --panel: #111417;
            --panel-2: #151a1d;
            --line: #252d31;
            --text: #eef3f0;
            --muted: #9aa7a1;
            --accent: #2fd4bc;
            --accent-2: #d8b866;
            --danger: #e86d6d;
        }
        body {
            min-height: 100vh;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: var(--text);
            background: linear-gradient(135deg, #07080a 0%, #0f1416 48%, #111a18 100%);
        }
        .app-shell {
            height: 100vh;
            display: grid;
            grid-template-rows: 68px 1fr;
        }
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 28px;
            background: rgba(12, 15, 17, 0.92);
            border-bottom: 1px solid var(--line);
        }
        .brand h1 {
            font-size: 18px;
            font-weight: 650;
            letter-spacing: 0;
        }
        .brand span, .status-line {
            display: block;
            color: var(--muted);
            font-size: 12px;
            margin-top: 4px;
        }
        .top-actions {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .metric {
            min-width: 112px;
            padding: 8px 10px;
            border: 1px solid var(--line);
            background: #101316;
            border-radius: 8px;
        }
        .metric span {
            display: block;
            color: var(--muted);
            font-size: 11px;
        }
        .metric strong {
            display: block;
            margin-top: 3px;
            font-size: 13px;
            font-weight: 650;
        }
        .layout {
            min-height: 0;
            display: grid;
            grid-template-columns: minmax(0, 1fr) 340px;
            gap: 1px;
            background: var(--line);
        }
        .chat-main, .side-panel {
            min-height: 0;
            background: rgba(10, 12, 14, 0.96);
        }
        .chat-main {
            display: grid;
            grid-template-rows: 1fr auto;
        }
        .chat-container {
            overflow-y: auto;
            padding: 28px;
        }
        .message {
            max-width: 760px;
            margin-bottom: 16px;
            padding: 14px 16px;
            border: 1px solid var(--line);
            border-radius: 8px;
            line-height: 1.7;
            font-size: 14px;
            white-space: pre-wrap;
        }
        .message.user {
            margin-left: auto;
            color: #06110f;
            background: var(--accent);
            border-color: #45e1cd;
        }
        .message.assistant {
            background: var(--panel);
        }
        .message.assistant strong {
            color: var(--accent-2);
        }
        .input-area {
            padding: 18px 28px 24px;
            background: #0c0f11;
            border-top: 1px solid var(--line);
        }
        .loading {
            display: none;
            color: var(--accent);
            font-size: 13px;
            margin-bottom: 10px;
        }
        .input-group {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 96px;
            gap: 10px;
        }
        input[type="text"] {
            width: 100%;
            min-height: 46px;
            padding: 0 14px;
            color: var(--text);
            background: var(--panel);
            border: 1px solid #2a3437;
            border-radius: 8px;
            font-size: 14px;
            outline: none;
        }
        input[type="text"]:focus {
            border-color: var(--accent);
        }
        button {
            min-height: 42px;
            padding: 0 16px;
            color: #06110f;
            background: var(--accent);
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 650;
        }
        button.secondary {
            color: var(--text);
            background: #1a2023;
            border: 1px solid var(--line);
        }
        button:hover { filter: brightness(1.08); }
        .side-panel {
            display: grid;
            grid-template-rows: auto 1fr auto;
            padding: 20px;
        }
        .panel-title {
            font-size: 13px;
            color: var(--muted);
            text-transform: uppercase;
            margin-bottom: 12px;
        }
        .source-list {
            overflow-y: auto;
            min-height: 0;
        }
        .source-card {
            padding: 12px;
            margin-bottom: 10px;
            background: var(--panel-2);
            border: 1px solid var(--line);
            border-radius: 8px;
        }
        .source-card strong {
            display: block;
            font-size: 13px;
            margin-bottom: 6px;
        }
        .source-card small {
            display: block;
            color: var(--muted);
            margin-bottom: 8px;
            line-height: 1.5;
        }
        .source-card p {
            color: #cbd6d1;
            font-size: 12px;
            line-height: 1.6;
        }
        .empty-state {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.7;
            padding: 12px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
        }
        .side-footer {
            padding-top: 16px;
            border-top: 1px solid var(--line);
        }
        @media (max-width: 920px) {
            .layout { grid-template-columns: 1fr; }
            .side-panel { display: none; }
            .topbar { padding: 0 16px; }
            .metric { display: none; }
            .chat-container { padding: 18px; }
            .input-area { padding: 14px 18px 18px; }
        }
    </style>
</head>
<body>
    <div class="app-shell">
        <header class="topbar">
            <div class="brand">
                <h1>智能客服工作台</h1>
                <span>基于企业知识库的 Agentic RAG 助手</span>
            </div>
            <div class="top-actions">
                <div class="metric"><span>知识库片段</span><strong id="docCount">{{ stats.document_count }}</strong></div>
                <div class="metric"><span>LLM</span><strong>{{ stats.model_name }}</strong></div>
                <button class="secondary" onclick="clearHistory()">清除对话</button>
            </div>
        </header>

        <main class="layout">
            <section class="chat-main">
                <div class="chat-container" id="chatContainer">
                    <div class="message assistant"><strong>您好，我是智能客服助手。</strong></div>
                </div>
                <div class="input-area">
                    <div class="loading" id="loading">正在生成回答...</div>
                    <div class="input-group">
                        <input type="text" id="questionInput" placeholder="请输入您的问题" onkeypress="if(event.key==='Enter') sendMessage()">
                        <button onclick="sendMessage()">发送</button>
                    </div>
                </div>
            </section>

            <aside class="side-panel">
                <div>
                    <div class="panel-title">参考来源</div>
                    <div class="status-line">最近一次回答的知识库命中片段会显示在这里。</div>
                </div>
                <div class="source-list" id="sourcePanel">
                    <div class="empty-state">暂无来源。提出一个知识库相关问题后，系统会展示文件名、chunk 和检索分数。</div>
                </div>
                <div class="side-footer">
                    <div class="panel-title">系统状态</div>
                    <div class="empty-state">Embedding: {{ stats.embedding_model }}<br>LangGraph: {{ stats.langgraph_enabled }}</div>
                </div>
            </aside>
        </main>
    </div>

    <script>
        const chatContainer = document.getElementById('chatContainer');
        const questionInput = document.getElementById('questionInput');
        const loading = document.getElementById('loading');
        const sourcePanel = document.getElementById('sourcePanel');

        async function sendMessage() {
            const question = questionInput.value.trim();
            if (!question) return;

            addMessage(question, 'user');
            questionInput.value = '';
            loading.style.display = 'block';

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({question: question, use_history: true})
                });
                const data = await response.json();

                if (data.success) {
                    addMessage(escapeHtml(data.answer), 'assistant');
                    renderSources(data.sources || [], data.agent_info || {});
                } else {
                    const errMsg = data.detail || data.message || '未知错误';
                    addMessage(`抱歉，出现错误: ${escapeHtml(errMsg)}`, 'assistant');
                }
            } catch (error) {
                addMessage('网络错误，请检查服务是否正常运行', 'assistant');
            } finally {
                loading.style.display = 'none';
            }
        }

        function addMessage(content, role) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            messageDiv.innerHTML = content;
            chatContainer.appendChild(messageDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        function renderSources(sources, agentInfo) {
            if (!sources.length) {
                sourcePanel.innerHTML = '<div class="empty-state">本次回答未引用知识库来源。</div>';
                return;
            }
            sourcePanel.innerHTML = sources.map((source, i) => {
                const metadata = source.metadata || {};
                const sourceName = source.source || metadata.source || '未知来源';
                const chunkInfo = source.chunk_id ? `chunk ${source.chunk_id}/${source.chunk_count || '?'}` : 'chunk ?';
                const vectorScore = source.vector_score !== null && source.vector_score !== undefined ? `向量 ${source.vector_score}` : '向量 N/A';
                const rerankScore = source.rerank_score !== null && source.rerank_score !== undefined ? `rerank ${source.rerank_score}` : 'rerank N/A';
                return `<div class="source-card">
                    <strong>来源 ${i + 1}: ${escapeHtml(sourceName)}</strong>
                    <small>${escapeHtml(chunkInfo)} · ${escapeHtml(vectorScore)} · ${escapeHtml(rerankScore)}</small>
                    <p>${escapeHtml((source.content || '').substring(0, 180))}</p>
                </div>`;
            }).join('');
        }

        async function clearHistory() {
            if (!confirm('确定要清除当前对话历史吗？')) return;
            try {
                await fetch('/api/history', {method: 'DELETE'});
                chatContainer.innerHTML = '<div class="message assistant"><strong>对话历史已清除。</strong></div>';
                sourcePanel.innerHTML = '<div class="empty-state">暂无来源。</div>';
            } catch (error) {
                alert('清除失败');
            }
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


ADMIN_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>知识库管理后台</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            min-height: 100vh;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: #eef3f0;
            background: linear-gradient(135deg, #07080a 0%, #101315 54%, #17211e 100%);
            padding: 28px;
        }
        .admin-shell {
            max-width: 980px;
            margin: 0 auto;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 20px;
            margin-bottom: 22px;
        }
        h1 { font-size: 24px; font-weight: 700; letter-spacing: 0; }
        .subtext { color: #9aa7a1; font-size: 13px; margin-top: 6px; }
        .grid {
            display: grid;
            grid-template-columns: minmax(0, 1fr) 300px;
            gap: 16px;
        }
        .panel {
            background: #111417;
            border: 1px solid #252d31;
            border-radius: 8px;
            padding: 18px;
        }
        .upload-zone {
            min-height: 220px;
            display: grid;
            place-items: center;
            text-align: center;
            border: 1px dashed #38504b;
            border-radius: 8px;
            background: #151a1d;
            cursor: pointer;
        }
        .upload-zone strong { display: block; font-size: 18px; margin-bottom: 8px; }
        .upload-zone span { color: #9aa7a1; font-size: 13px; }
        .stats {
            display: grid;
            gap: 10px;
        }
        .stat {
            padding: 12px;
            background: #151a1d;
            border: 1px solid #252d31;
            border-radius: 8px;
        }
        .stat span { display: block; color: #9aa7a1; font-size: 12px; }
        .stat strong { display: block; margin-top: 5px; font-size: 15px; }
        button {
            width: 100%;
            min-height: 42px;
            margin-top: 12px;
            border: none;
            border-radius: 8px;
            font-weight: 650;
            cursor: pointer;
        }
        .primary { color: #06110f; background: #2fd4bc; }
        .danger { color: #170606; background: #e86d6d; }
        .status {
            min-height: 42px;
            margin-top: 14px;
            color: #cbd6d1;
            font-size: 13px;
            line-height: 1.6;
        }
        .denied {
            max-width: 560px;
            margin: 80px auto;
            padding: 24px;
            background: #111417;
            border: 1px solid #3a2424;
            border-radius: 8px;
        }
        @media (max-width: 800px) {
            body { padding: 18px; }
            .grid { grid-template-columns: 1fr; }
            .header { display: block; }
        }
    </style>
</head>
<body>
    <div class="admin-shell">
        <div class="header">
            <div>
                <h1>知识库管理后台</h1>
                <div class="subtext">管理员上传的文档会进入统一知识库，普通用户页面不提供上传入口。</div>
            </div>
            <div class="subtext">Token 已校验</div>
        </div>
        <div class="grid">
            <section class="panel">
                <div class="upload-zone" onclick="document.getElementById('fileInput').click()">
                    <div>
                        <strong>上传知识库文档</strong>
                        <span>支持 TXT、PDF、DOCX、Markdown</span>
                    </div>
                    <input type="file" id="fileInput" style="display:none" accept=".txt,.pdf,.docx,.md" onchange="uploadFile(this)">
                </div>
                <div class="status" id="uploadStatus">请选择要纳入知识库的文档。</div>
            </section>
            <aside class="panel">
                <div class="stats">
                    <div class="stat"><span>知识库片段</span><strong id="docCount">{{ stats.document_count }}</strong></div>
                    <div class="stat"><span>Embedding</span><strong>{{ stats.embedding_model }}</strong></div>
                    <div class="stat"><span>LLM</span><strong>{{ stats.model_name }}</strong></div>
                </div>
                <button class="primary" onclick="updateStats()">刷新状态</button>
                <button class="danger" onclick="clearKnowledgeBase()">清空知识库</button>
                <div class="status" id="adminStatus"></div>
            </aside>
        </div>
    </div>

    <script>
        const adminToken = "{{ admin_token }}";
        const uploadStatus = document.getElementById('uploadStatus');
        const adminStatus = document.getElementById('adminStatus');

        async function uploadFile(input) {
            const file = input.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);
            formData.append('token', adminToken);
            uploadStatus.textContent = '正在解析、切块并写入知识库...';

            try {
                const response = await fetch('/api/upload', { method: 'POST', body: formData });
                const data = await response.json();
                if (response.status === 409) {
                    uploadStatus.textContent = '该文档已存在于知识库中。';
                } else if (response.ok && data.status === 'success') {
                    uploadStatus.textContent = `${data.file_name} 已写入知识库，新增 ${data.chunk_count} 个片段。`;
                    updateStats();
                } else {
                    uploadStatus.textContent = data.detail || data.message || '上传失败。';
                }
            } catch (error) {
                uploadStatus.textContent = '上传失败，请检查服务状态。';
            }
            input.value = '';
        }

        async function updateStats() {
            try {
                const response = await fetch('/api/stats');
                const data = await response.json();
                document.getElementById('docCount').textContent = data.document_count;
                adminStatus.textContent = '状态已刷新。';
            } catch (error) {
                adminStatus.textContent = '刷新失败。';
            }
        }

        async function clearKnowledgeBase() {
            if (!confirm('确定要清空知识库吗？此操作不可恢复。')) return;
            try {
                const response = await fetch(`/api/documents/all?token=${encodeURIComponent(adminToken)}`, {method: 'DELETE'});
                const data = await response.json();
                if (response.ok) {
                    adminStatus.textContent = data.message || '知识库已清空。';
                    updateStats();
                } else {
                    adminStatus.textContent = data.detail || '清空失败。';
                }
            } catch (error) {
                adminStatus.textContent = '清空失败，请检查服务状态。';
            }
        }
    </script>
</body>
</html>
"""


ADMIN_DENIED_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>无权限</title>
</head>
<body style="margin:0;min-height:100vh;background:#07080a;color:#eef3f0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;display:grid;place-items:center;">
    <div style="max-width:520px;padding:24px;background:#111417;border:1px solid #3a2424;border-radius:8px;">
        <h1 style="font-size:22px;margin-bottom:10px;">无权限访问管理后台</h1>
        <p style="color:#9aa7a1;line-height:1.7;">请使用正确的管理员 token 访问，例如 /admin?token=你的管理员token。</p>
    </div>
</body>
</html>
"""


COMPLIANCE_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>合规审查工作台</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        :root {
            --bg: #07080a;
            --panel: #111417;
            --panel-2: #151a1d;
            --line: #252d31;
            --text: #eef3f0;
            --muted: #9aa7a1;
            --accent: #2fd4bc;
            --accent-2: #d8b866;
            --danger: #e86d6d;
            --critical: #e85d5d;
            --high: #e8a65d;
            --medium: #d8c866;
            --low: #5dbe8a;
            --pass: #5da8e8;
        }
        body {
            min-height: 100vh;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            color: var(--text);
            background: linear-gradient(135deg, #07080a 0%, #0f1416 48%, #111a18 100%);
        }
        .app-shell {
            height: 100vh;
            display: grid;
            grid-template-rows: 68px 1fr;
        }
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 28px;
            background: rgba(12, 15, 17, 0.92);
            border-bottom: 1px solid var(--line);
        }
        .brand h1 {
            font-size: 18px;
            font-weight: 650;
            letter-spacing: 0;
        }
        .brand span, .status-line {
            display: block;
            color: var(--muted);
            font-size: 12px;
            margin-top: 4px;
        }
        .top-actions {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .metric {
            min-width: 112px;
            padding: 8px 10px;
            border: 1px solid var(--line);
            background: #101316;
            border-radius: 8px;
        }
        .metric span {
            display: block;
            color: var(--muted);
            font-size: 11px;
        }
        .metric strong {
            display: block;
            margin-top: 3px;
            font-size: 13px;
            font-weight: 650;
        }
        .layout {
            min-height: 0;
            display: grid;
            grid-template-columns: 380px minmax(0, 1fr);
            gap: 1px;
            background: var(--line);
        }
        .side-panel {
            min-height: 0;
            overflow-y: auto;
            background: rgba(10, 12, 14, 0.96);
            padding: 24px;
        }
        .main-panel {
            min-height: 0;
            overflow-y: auto;
            background: rgba(10, 12, 14, 0.96);
            padding: 24px;
        }
        .panel-title {
            font-size: 13px;
            color: var(--muted);
            text-transform: uppercase;
            margin-bottom: 12px;
            letter-spacing: 0.5px;
        }
        .upload-zone {
            min-height: 140px;
            display: grid;
            place-items: center;
            text-align: center;
            border: 1px dashed #38504b;
            border-radius: 8px;
            background: var(--panel-2);
            cursor: pointer;
            margin-bottom: 20px;
            padding: 20px;
            transition: border-color 0.2s;
        }
        .upload-zone:hover { border-color: var(--accent); }
        .upload-zone strong { display: block; font-size: 16px; margin-bottom: 6px; }
        .upload-zone span { color: var(--muted); font-size: 12px; }
        .file-info {
            padding: 10px 14px;
            margin-bottom: 16px;
            background: var(--panel);
            border: 1px solid var(--accent);
            border-radius: 8px;
            font-size: 13px;
            display: none;
        }
        .file-info .name { font-weight: 650; }
        .file-info .size { color: var(--muted); margin-left: 6px; }
        .dim-section { margin-bottom: 20px; }
        .dim-toggle {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }
        .dim-toggle button {
            background: none;
            border: none;
            color: var(--accent);
            cursor: pointer;
            font-size: 12px;
            padding: 2px 6px;
        }
        .dim-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
        }
        .dim-item {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 10px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 6px;
            cursor: pointer;
            font-size: 13px;
            transition: border-color 0.15s;
        }
        .dim-item.checked { border-color: var(--accent); background: #0f1a18; }
        .dim-item input { accent-color: var(--accent); }
        .dim-item label { cursor: pointer; flex: 1; }
        .dim-item .desc { display: block; font-size: 10px; color: var(--muted); margin-top: 2px; }
        button {
            min-height: 42px;
            padding: 0 16px;
            color: #06110f;
            background: var(--accent);
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 650;
        }
        button:hover { filter: brightness(1.08); }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        button.secondary {
            color: var(--text);
            background: #1a2023;
            border: 1px solid var(--line);
        }
        .btn-full { width: 100%; margin-top: 6px; }
        .loading {
            display: none;
            color: var(--accent);
            font-size: 13px;
            line-height: 1.8;
            padding: 12px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            margin-top: 12px;
        }
        .loading.show { display: block; }
        .empty-state {
            color: var(--muted);
            font-size: 13px;
            line-height: 1.7;
            padding: 12px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
        }
        /* Report styles */
        .risk-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 12px;
        }
        .risk-critical { color: #fff; background: var(--critical); }
        .risk-high { color: #1a0a00; background: var(--high); }
        .risk-medium { color: #1a1800; background: var(--medium); }
        .risk-low { color: #061a0e; background: var(--low); }
        .risk-pass { color: #06101a; background: var(--pass); }
        .report-header {
            padding: 20px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            margin-bottom: 16px;
        }
        .report-header h2 { font-size: 20px; margin-bottom: 8px; }
        .report-header .meta { color: var(--muted); font-size: 12px; }
        .dim-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .dim-tag {
            padding: 2px 8px;
            font-size: 11px;
            background: var(--panel-2);
            border: 1px solid var(--line);
            border-radius: 4px;
            color: var(--muted);
        }
        .summary-text {
            padding: 16px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            margin-bottom: 16px;
            line-height: 1.7;
            font-size: 14px;
            white-space: pre-wrap;
        }
        .finding-card {
            padding: 16px;
            margin-bottom: 12px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            border-left: 4px solid var(--line);
        }
        .finding-card.sev-critical { border-left-color: var(--critical); }
        .finding-card.sev-high { border-left-color: var(--high); }
        .finding-card.sev-medium { border-left-color: var(--medium); }
        .finding-card.sev-low { border-left-color: var(--low); }
        .finding-header {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 10px;
        }
        .finding-header .badge {
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 650;
        }
        .badge-critical { color: #fff; background: var(--critical); }
        .badge-high { color: #1a0a00; background: var(--high); }
        .badge-medium { color: #1a1800; background: var(--medium); }
        .badge-low { color: #061a0e; background: var(--low); }
        .finding-header .dim-label {
            font-size: 11px;
            color: var(--muted);
            padding: 2px 6px;
            background: var(--panel-2);
            border-radius: 4px;
        }
        .finding-title { font-size: 15px; font-weight: 650; margin-bottom: 8px; }
        .finding-desc { font-size: 13px; line-height: 1.6; color: #cbd6d1; margin-bottom: 10px; }
        .finding-block {
            padding: 10px 12px;
            margin-bottom: 8px;
            background: var(--panel-2);
            border-radius: 6px;
            font-size: 13px;
            line-height: 1.5;
        }
        .finding-block .label {
            font-size: 11px;
            color: var(--muted);
            margin-bottom: 4px;
            text-transform: uppercase;
        }
        .finding-recommendation {
            padding: 10px 12px;
            background: rgba(47, 212, 188, 0.06);
            border: 1px solid rgba(47, 212, 188, 0.2);
            border-radius: 6px;
            font-size: 13px;
            line-height: 1.5;
        }
        .finding-recommendation .label { color: var(--accent); }
        .missing-section {
            padding: 16px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            margin-bottom: 16px;
        }
        .missing-section h3 { font-size: 15px; margin-bottom: 10px; }
        .missing-section li {
            font-size: 13px;
            color: var(--muted);
            margin-bottom: 6px;
            margin-left: 18px;
        }
        .sources-section {
            padding: 16px;
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
        }
        .source-card {
            padding: 10px 12px;
            margin-bottom: 8px;
            background: var(--panel-2);
            border: 1px solid var(--line);
            border-radius: 6px;
            font-size: 12px;
        }
        .source-card strong { font-size: 13px; display: block; margin-bottom: 4px; }
        .source-card small { color: var(--muted); }
        .source-card p { color: #cbd6d1; margin-top: 6px; line-height: 1.5; }
        @media (max-width: 900px) {
            .layout { grid-template-columns: 1fr; }
            .side-panel { max-height: none; border-bottom: 1px solid var(--line); }
            .topbar { padding: 0 16px; }
            .metric { display: none; }
        }
    </style>
</head>
<body>
    <div class="app-shell">
        <header class="topbar">
            <div class="brand">
                <h1>合规审查工作台</h1>
                <span>合同 / 文档多维度合规审查，基于企业知识库标准</span>
            </div>
            <div class="top-actions">
                <div class="metric"><span>知识库片段</span><strong id="docCount">{{ stats.document_count }}</strong></div>
                <div class="metric"><span>LLM</span><strong>{{ stats.model_name }}</strong></div>
            </div>
        </header>

        <main class="layout">
            <aside class="side-panel">
                <div class="panel-title">合同上传</div>
                <div class="upload-zone" onclick="document.getElementById('fileInput').click()">
                    <div>
                        <strong>上传合同文档</strong>
                        <span>支持 TXT、PDF、DOCX、Markdown</span>
                    </div>
                    <input type="file" id="fileInput" style="display:none" accept=".txt,.pdf,.docx,.md" onchange="handleFileSelect(this)">
                </div>
                <div class="file-info" id="fileInfo">
                    <span class="name" id="fileName"></span>
                    <span class="size" id="fileSize"></span>
                </div>

                <div class="dim-section">
                    <div class="dim-toggle">
                        <div class="panel-title" style="margin-bottom:0">审查维度</div>
                        <button onclick="toggleAllDims()" style="font-size:11px;min-height:auto;padding:2px 8px;background:transparent;color:var(--accent);border:1px solid var(--line);border-radius:4px;">全选/取消</button>
                    </div>
                    <div class="dim-grid" id="dimGrid">
                        {{ compliance_dimensions }}
                    </div>
                </div>

                <button class="btn-full" id="reviewBtn" onclick="startReview()">开始审查</button>

                <div class="loading" id="loading">
                    <div id="loadingText">准备审查...</div>
                </div>

                <div style="margin-top:20px;padding-top:16px;border-top:1px solid var(--line);">
                    <div class="panel-title">历史报告</div>
                    <div id="historyList">
                        <div class="empty-state">暂无历史报告</div>
                    </div>
                </div>
            </aside>

            <section class="main-panel" id="reportPanel">
                <div class="empty-state" style="margin-top:40px;text-align:center;padding:60px 20px;">
                    <div style="font-size:48px;margin-bottom:16px;opacity:0.6">📋</div>
                    <div style="font-size:15px;margin-bottom:6px;">合规审查报告将在此展示</div>
                    <div style="font-size:12px;color:var(--muted);">请上传合同文档并选择审查维度后点击"开始审查"</div>
                </div>
            </section>
        </main>
    </div>

    <script>
        const adminToken = "{{ admin_token }}";
        let selectedFile = null;
        let currentReport = null;

        // --- 维度勾选框交互 ---
        document.querySelectorAll('.dim-item').forEach(item => {
            item.addEventListener('click', function(e) {
                if (e.target.tagName === 'INPUT') return;
                const cb = this.querySelector('input');
                cb.checked = !cb.checked;
                this.classList.toggle('checked', cb.checked);
            });
        });
        document.querySelectorAll('.dim-item input').forEach(cb => {
            cb.addEventListener('change', function() {
                this.closest('.dim-item').classList.toggle('checked', this.checked);
            });
        });

        function toggleAllDims() {
            const all = document.querySelectorAll('.dim-item input');
            const anyUnchecked = Array.from(all).some(cb => !cb.checked);
            all.forEach(cb => {
                cb.checked = anyUnchecked;
                cb.closest('.dim-item').classList.toggle('checked', anyUnchecked);
            });
        }

        function getSelectedDimensions() {
            const checked = document.querySelectorAll('.dim-item input:checked');
            return Array.from(checked).map(cb => cb.value);
        }

        // --- 文件选择 ---
        function handleFileSelect(input) {
            const file = input.files[0];
            if (!file) return;
            selectedFile = file;
            document.getElementById('fileName').textContent = file.name;
            document.getElementById('fileSize').textContent = formatSize(file.size);
            document.getElementById('fileInfo').style.display = 'block';
        }

        function formatSize(bytes) {
            if (bytes < 1024) return bytes + ' B';
            if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
            return (bytes / 1048576).toFixed(1) + ' MB';
        }

        // --- 审查流程 ---
        async function startReview() {
            if (!selectedFile) {
                alert('请先选择合同文档');
                return;
            }

            const dims = getSelectedDimensions();
            if (dims.length === 0) {
                alert('请至少选择一个审查维度');
                return;
            }

            const btn = document.getElementById('reviewBtn');
            const loading = document.getElementById('loading');
            btn.disabled = true;
            loading.classList.add('show');

            const stages = ['正在解析合同文档...', '正在检索知识库合规标准...', '正在逐维度审查...', '正在生成审查报告...'];
            let stageIdx = 0;
            document.getElementById('loadingText').textContent = stages[0];
            const stageInterval = setInterval(() => {
                stageIdx = (stageIdx + 1) % stages.length;
                document.getElementById('loadingText').textContent = stages[stageIdx];
            }, 3000);

            try {
                const formData = new FormData();
                formData.append('file', selectedFile);
                formData.append('dimensions', dims.join(','));
                formData.append('token', adminToken);
                formData.append('tenant_id', 'public');

                const response = await fetch('/api/compliance/review', {
                    method: 'POST',
                    body: formData
                });

                clearInterval(stageInterval);

                if (!response.ok) {
                    const err = await response.json();
                    throw new Error(err.detail || '审查失败');
                }

                const data = await response.json();
                currentReport = data;
                renderReport(data);
                document.getElementById('loadingText').textContent = '审查完成 ✓';
                setTimeout(() => loading.classList.remove('show'), 1500);
                loadHistory();

            } catch (error) {
                clearInterval(stageInterval);
                loading.classList.remove('show');
                alert('审查失败: ' + error.message);
                console.error(error);
            } finally {
                btn.disabled = false;
            }
        }

        // --- 报告渲染 ---
        function renderReport(data) {
            const panel = document.getElementById('reportPanel');

            const riskClass = 'risk-' + (data.overall_risk_level || 'pass');
            const dimTags = (data.dimensions_reviewed || []).map(d => {
                const label = dimLabels[d] || d;
                return `<span class="dim-tag">${escapeHtml(label)}</span>`;
            }).join('');

            let findingsHTML = '';
            if (data.findings && data.findings.length > 0) {
                findingsHTML = data.findings.map(f => `
                    <div class="finding-card sev-${f.severity}">
                        <div class="finding-header">
                            <span class="badge badge-${f.severity}">${escapeHtml(f.severity_label || f.severity)}</span>
                            <span class="dim-label">${escapeHtml(f.dimension_label || f.dimension)}</span>
                        </div>
                        <div class="finding-title">${escapeHtml(f.title)}</div>
                        <div class="finding-desc">${escapeHtml(f.description)}</div>
                        <div class="finding-block">
                            <div class="label">合同条款</div>
                            ${escapeHtml(f.contract_clause)}
                        </div>
                        <div class="finding-block">
                            <div class="label">标准依据 (${escapeHtml(f.source_citation)})</div>
                            ${escapeHtml(f.standard_reference)}
                        </div>
                        <div class="finding-recommendation">
                            <div class="label">整改建议</div>
                            ${escapeHtml(f.recommendation)}
                        </div>
                    </div>
                `).join('');
            } else {
                findingsHTML = '<div class="empty-state">未发现合规风险。</div>';
            }

            let missingHTML = '';
            if (data.missing_clauses && data.missing_clauses.length > 0) {
                const items = data.missing_clauses.map(c => `<li>${escapeHtml(c)}</li>`).join('');
                missingHTML = `
                    <div class="missing-section">
                        <h3>⚠️ 缺失条款 (${data.missing_clauses.length} 项)</h3>
                        <ul>${items}</ul>
                    </div>`;
            }

            let sourcesHTML = '';
            if (data.sources && data.sources.length > 0) {
                sourcesHTML = `
                    <div class="sources-section">
                        <div class="panel-title">参考来源 (知识库)</div>
                        ${data.sources.slice(0, 8).map((s, i) => `
                            <div class="source-card">
                                <strong>source ${i + 1}: ${escapeHtml(s.source || '未知来源')}</strong>
                                <small>chunk ${s.chunk_id || '?'}/${s.chunk_count || '?'} · vector ${s.vector_score || 'N/A'} · rerank ${s.rerank_score || 'N/A'}</small>
                                <p>${escapeHtml((s.content || '').substring(0, 200))}</p>
                            </div>
                        `).join('')}
                    </div>`;
            }

            panel.innerHTML = `
                <div class="report-header">
                    <span class="risk-badge ${riskClass}">${escapeHtml(data.overall_risk_label || data.overall_risk_level)}</span>
                    <h2>${escapeHtml(data.contract_name || '审查报告')}</h2>
                    <div class="meta">
                        审查维度: ${data.dimensions_reviewed ? data.dimensions_reviewed.length : 0} 个 ·
                        发现: ${data.findings ? data.findings.length : 0} 条 ·
                        缺失条款: ${data.missing_clauses ? data.missing_clauses.length : 0} 项
                    </div>
                    <div class="dim-tags">${dimTags}</div>
                </div>

                <div class="summary-text">${escapeHtml(data.summary || '无总结。')}</div>

                ${missingHTML}

                <div class="panel-title" style="margin-bottom:12px;">审查发现</div>
                ${findingsHTML}

                ${sourcesHTML}

                <div style="margin-top:20px;display:flex;gap:10px;">
                    <button onclick="copyReport()" class="secondary">复制报告</button>
                    <button onclick="downloadReport()" class="secondary">下载报告 (JSON)</button>
                </div>
            `;
        }

        // --- 历史报告 ---
        async function loadHistory() {
            try {
                const response = await fetch(`/api/compliance/reports?token=${encodeURIComponent(adminToken)}`);
                const data = await response.json();
                if (!data.success || !data.reports || data.reports.length === 0) {
                    document.getElementById('historyList').innerHTML = '<div class="empty-state">暂无历史报告</div>';
                    return;
                }
                document.getElementById('historyList').innerHTML = data.reports.slice(0, 10).map(r => {
                    const riskLabel = r.overall_risk_label || r.overall_risk_level || 'pass';
                    return `<div class="source-card" style="cursor:pointer;" onclick="loadReport('${escapeHtml(r.review_id)}')">
                        <strong>${escapeHtml(r.contract_name || '未命名')}</strong>
                        <small>${riskLabel} · ${r.findings_count} 条发现 · ${escapeHtml(r.created_at || '')}</small>
                    </div>`;
                }).join('');
            } catch (e) {
                // 静默失败
            }
        }

        async function loadReport(reviewId) {
            try {
                const response = await fetch(`/api/compliance/report/${encodeURIComponent(reviewId)}?token=${encodeURIComponent(adminToken)}`);
                const data = await response.json();
                if (data.success && data.report) {
                    currentReport = data.report;
                    data.report.overall_risk_level = data.report.overall_risk_level || 'pass';
                    data.report.overall_risk_label = data.report.overall_risk_label || data.report.overall_risk_level;
                    data.report.sources = data.report.sources || [];
                    data.report.dimensions_reviewed = data.report.dimensions_reviewed || [];
                    renderReport(data.report);
                }
            } catch (e) {
                alert('加载报告失败');
            }
        }

        function copyReport() {
            if (!currentReport) return;
            const text = currentReport.summary || JSON.stringify(currentReport, null, 2);
            navigator.clipboard.writeText(text).then(() => {
                alert('报告已复制到剪贴板');
            }).catch(() => {
                alert('复制失败，请手动复制');
            });
        }

        function downloadReport() {
            if (!currentReport) return;
            const blob = new Blob([JSON.stringify(currentReport, null, 2)], {type: 'application/json'});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = (currentReport.contract_name || 'compliance_report') + '.json';
            a.click();
            URL.revokeObjectURL(url);
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        }

        // 维度标签映射（与后端同步）
        const dimLabels = {
            'breach': '违约责任',
            'ip': '知识产权',
            'confidentiality': '保密条款',
            'payment': '付款条款',
            'regulatory': '合规风险',
            'dispute': '争议解决'
        };

        // 初始加载历史
        loadHistory();
    </script>
</body>
</html>
"""


# API端点
def render_template(template: str, stats: dict, admin_token: str = "", extra: dict = None) -> str:
    html = (template
            .replace("{{ stats.document_count }}", str(stats["document_count"]))
            .replace("{{ stats.model_name }}", stats["model_name"])
            .replace("{{ stats.embedding_model }}", stats["embedding_model"])
            .replace("{{ stats.langgraph_enabled }}", "启用" if config.enable_langgraph else "关闭")
            .replace("{{ admin_token }}", admin_token))
    if extra:
        for key, value in extra.items():
            html = html.replace("{{ " + key + " }}", str(value))
    return html


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Web界面"""
    stats = get_stats_data()
    return HTMLResponse(content=render_template(HTML_TEMPLATE, stats))


@app.get("/admin", response_class=HTMLResponse)
async def admin_home(request: Request):
    """知识库管理后台"""
    token = request.query_params.get("token", "")
    if token and is_admin_request(request, token):
        response = RedirectResponse(url="/admin", status_code=303)
        response.set_cookie(
            ADMIN_COOKIE_NAME,
            token,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
        return response
    if not is_admin_request(request):
        return HTMLResponse(content=ADMIN_DENIED_TEMPLATE, status_code=403)

    stats = get_stats_data()
    return HTMLResponse(content=render_template(ADMIN_TEMPLATE, stats, admin_token=""))


@app.get("/compliance", response_class=HTMLResponse)
async def compliance_home(request: Request):
    """Contract compliance review workspace."""
    token = request.query_params.get("token", "")
    if token and is_admin_request(request, token):
        response = RedirectResponse(url="/compliance", status_code=303)
        response.set_cookie(
            ADMIN_COOKIE_NAME,
            token,
            httponly=True,
            samesite="lax",
            secure=request.url.scheme == "https",
        )
        return response

    from compliance_review import REVIEW_DIMENSIONS

    stats = get_stats_data()
    dimensions = [
        {
            "key": key,
            "label": info.get("label", key),
            "description": info.get("description", ""),
        }
        for key, info in REVIEW_DIMENSIONS.items()
    ]
    bootstrap = json.dumps(
        {
            "adminToken": token if is_admin_request(request, token) else "",
            "stats": stats,
            "dimensions": dimensions,
            "limits": {
                "maxUploadMB": round(config.compliance_max_upload_bytes / 1024 / 1024, 1),
                "maxContractChars": config.compliance_max_contract_chars,
            },
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")
    html = f"""<!DOCTYPE html>
<html lang=\"zh-CN\">
<head>
    <meta charset=\"UTF-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">
    <title>AI 合同合规审查助手</title>
    <link rel=\"stylesheet\" href=\"/static/compliance/app.css\">
</head>
<body>
    <div id=\"app\"></div>
    <script>window.__COMPLIANCE_BOOTSTRAP__ = {bootstrap};</script>
    <script src=\"/static/compliance/app.js\" defer></script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.post("/api/chat")
async def chat(request: Request, body: ChatRequest):
    """对话接口"""
    try:
        vector_store, llm, history_manager = init_services()
        question = body.question.strip()
        session_id = body.session_id or "default"
        retrieval_filters = build_retrieval_filters(body, is_trusted_security_context(request))

        if not question:
            return ChatResponse(success=False, message="问题不能为空", answer="")

        logger.info(f"用户提问: {question[:50]}...")

        # 1. 获取历史对话（带总结）
        history_text = ""
        if body.use_history:
            # 检查是否需要总结
            if history_manager.should_summarize(session_id):
                history_manager.summarize_history(llm, session_id)
            history_text = history_manager.get_history_for_prompt(session_id)

        # 2. LangGraph 工作流：route -> retrieve -> grade -> rewrite -> generate -> verify
        if config.enable_langgraph and AgentGraphRAGService is not None:
            try:
                agentic_rag = AgentGraphRAGService(vector_store, llm)
                result = agentic_rag.run(question, history_text, retrieval_filters)
            except Exception as e:
                logger.warning(f"LangGraph 执行失败，回退到 Agentic-lite: {str(e)}")
                agentic_rag = AgenticRAGService(vector_store, llm)
                result = agentic_rag.run(question, history_text, retrieval_filters)
                result.agent_info["graph_enabled"] = False
                result.agent_info["graph_fallback_reason"] = str(e)
        else:
            agentic_rag = AgenticRAGService(vector_store, llm)
            result = agentic_rag.run(question, history_text, retrieval_filters)
            result.agent_info["graph_enabled"] = False

        # 3. 保存对话历史
        if body.use_history:
            history_manager.add_message("user", question, session_id)
            history_manager.add_message("assistant", result.answer, session_id)

        # 4. 准备来源信息
        sources = build_sources(result.sources)

        logger.info(f"回答完成，长度: {len(result.answer)}")

        return ChatResponse(
            answer=result.answer,
            sources=sources,
            success=True,
            message="success",
            rewritten_query=result.rewritten_query,
            knowledge_sufficient=result.knowledge_sufficient,
            retrieval_info={
                "candidate_k": config.retrieval_candidate_k,
                "top_k": config.rerank_top_k,
                "score_threshold": config.retrieval_score_threshold,
                "reranker_enabled": config.enable_reranker,
                "query_rewrite_enabled": config.enable_query_rewrite,
                "agentic_max_rewrites": config.agentic_max_rewrites,
                "langgraph_enabled": config.enable_langgraph,
                "keyword_candidate_k": config.keyword_candidate_k,
                "hybrid_max_rerank_candidates": config.hybrid_max_rerank_candidates,
                "hybrid_vector_weight": config.hybrid_vector_weight,
                "hybrid_keyword_weight": config.hybrid_keyword_weight,
                "filters": retrieval_filters,
                "session_id": session_id
            },
            agent_info=result.agent_info
        )

    except Exception as e:
        logger.error(f"对话失败: {str(e)}")
        return ChatResponse(success=False, message=str(e), answer=f"抱歉，系统错误: {str(e)}")


@app.post("/api/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    token: Optional[str] = Form(None),
    tenant_id: str = Form("public"),
    department: str = Form("general"),
    doc_type: str = Form("general"),
    business_domain: str = Form("general"),
    tags: Optional[str] = Form(None),
    version: str = Form("v1"),
    access_level: str = Form("public"),
    allowed_roles: Optional[str] = Form(None),
    status: str = Form("active"),
    title: Optional[str] = Form(None),
    is_public: bool = Form(True),
):
    """文档上传接口"""
    reserved_md5 = ""
    try:
        require_admin_request(request, token)
        vector_store, _, _ = init_services()

        # 检查文件类型
        if not FileParser.is_supported(file.filename):
            raise HTTPException(status_code=400, detail=f"不支持的文件类型，请上传: {', '.join(FileParser.SUPPORTED_EXTENSIONS)}")

        # 读取文件内容
        content = await file.read()
        if len(content) > config.max_upload_bytes:
            max_mb = round(config.max_upload_bytes / 1024 / 1024, 1)
            raise HTTPException(status_code=413, detail=f"文件过大，最大允许 {max_mb} MB")

        # 解析并原子预留 MD5，避免并发上传重复入库
        text = FileParser.parse(content, file.filename)
        md5_hex = FileParser.calculate_md5(content)

        if not text:
            raise HTTPException(status_code=400, detail="无法解析文件内容")

        if not FileParser.reserve_md5(md5_hex):
            raise HTTPException(status_code=409, detail="该文档已存在于知识库中")
        reserved_md5 = md5_hex

        # 文本分割（结构化标题优先，失败时降级语义/固定长度分割）
        chunk_objects = split_document_text(text, file.filename)
        chunks = [chunk.content for chunk in chunk_objects]
        logger.info(f"文档切块完成: {len(chunks)} 段")
        if not chunks:
            FileParser.remove_md5_values([md5_hex])
            reserved_md5 = ""
            raise HTTPException(status_code=400, detail="文件内容为空或无法切分")

        # 元数据
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        file_ext = FileParser.get_extension(file.filename).lstrip(".")
        metadata = {
            "doc_id": build_doc_id(file.filename, md5_hex),
            "source": file.filename,
            "file_name": file.filename,
            "file_type": file_ext,
            "chunk_type": "text",
            "tenant_id": tenant_id or "public",
            "department": department or "general",
            "access_level": access_level or "public",
            "allowed_roles": parse_list_field(allowed_roles),
            "is_public": is_public,
            "doc_type": doc_type or "general",
            "business_domain": business_domain or "general",
            "tags": parse_list_field(tags),
            "version": version or "v1",
            "status": status or "active",
            "title": title or os.path.splitext(file.filename)[0],
            "section_title": "",
            "heading_path": "",
            "page": None,
            "language": "zh-CN",
            "create_time": now,
            "created_at": now,
            "updated_at": now,
            "file_size": len(content),
            "chunk_count": len(chunks),
            "md5": md5_hex
        }

        # 添加到向量存储
        chunk_metadatas = []
        for i, chunk in enumerate(chunk_objects, start=1):
            chunk_metadata = dict(metadata)
            chunk_metadata.update(chunk.metadata)
            chunk_metadata["chunk_id"] = i
            chunk_metadatas.append(chunk_metadata)

        vector_store.add_documents(chunks, metadatas=chunk_metadatas)

        logger.info(f"文件上传成功: {file.filename}, 分割为 {len(chunks)} 段")

        return {
            "status": "success",
            "message": f"成功添加 {len(chunks)} 个文本段",
            "file_name": file.filename,
            "chunk_count": len(chunks),
            "metadata": {
                "doc_id": metadata["doc_id"],
                "tenant_id": metadata["tenant_id"],
                "department": metadata["department"],
                "doc_type": metadata["doc_type"],
                "business_domain": metadata["business_domain"],
                "tags": metadata["tags"],
                "version": metadata["version"],
                "status": metadata["status"],
                "access_level": metadata["access_level"]
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        if reserved_md5:
            FileParser.remove_md5_values([reserved_md5])
        logger.error(f"文件上传失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """获取系统统计信息"""
    try:
        return get_stats_data()
    except Exception as e:
        logger.error(f"获取统计失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents")
async def list_documents(request: Request, token: Optional[str] = None):
    """列出知识库文档"""
    try:
        require_admin_request(request, token)
        vector_store, _, _ = init_services()
        return {
            "status": "success",
            "documents": vector_store.list_documents()
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"列出知识库文档失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/documents/id/{doc_id}")
async def delete_document(doc_id: str, request: Request, token: Optional[str] = None):
    """按 doc_id 删除知识库文档"""
    try:
        require_admin_request(request, token)
        vector_store, _, _ = init_services()
        result = vector_store.delete_document_by_doc_id(doc_id)
        if not result["deleted"]:
            raise HTTPException(status_code=404, detail="文档不存在")
        FileParser.remove_md5_values(result.get("removed_md5", []))
        return {
            "status": "success",
            "doc_id": doc_id,
            **result
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除知识库文档失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


def get_stats_data():
    """Get lightweight stats without forcing model/vector initialization."""
    try:
        document_count = vector_store.get_collection_size() if vector_store else 0
    except Exception as e:
        logger.warning(f"????????: {str(e)}")
        document_count = 0

    try:
        history_stats = history_manager.get_stats() if history_manager else {}
    except Exception as e:
        logger.warning(f"????????: {str(e)}")
        history_stats = {}

    return {
        "document_count": document_count,
        "model_name": config.deepseek_model if config.llm_type == "deepseek" else config.ollama_llm_model,
        "embedding_model": config.ollama_embedding_model,
        "faiss_index_path": config.faiss_index_path,
        "history_stats": history_stats,
    }


@app.delete("/api/documents/all")
async def delete_all_documents(request: Request):
    """清空知识库"""
    try:
        require_admin_request(request)
        vector_store, _, _ = init_services()
        vector_store.delete_all_documents()

        # 清空MD5记录
        FileParser.clear_all_md5()

        logger.info("知识库已清空")
        return {"status": "success", "message": "知识库已清空"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"清空知识库失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/history")
async def clear_chat_history(request: Request, session_id: Optional[str] = "default", token: Optional[str] = None):
    """清除对话历史"""
    try:
        require_admin_request(request, token)
        _, _, history_manager = init_services()
        history_manager.clear_history(session_id)
        return {"status": "success", "message": "对话历史已清除"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"清除历史失败: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """健康检查"""
    services = {
        "vector_store": "ready" if vector_store is not None else "not_initialized",
        "llm": "ready" if llm is not None else "not_initialized",
    }
    is_ready = all(value == "ready" for value in services.values())
    if not is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "degraded",
                "timestamp": datetime.now().isoformat(),
                "services": services,
            },
        )
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "services": services
    }


if __name__ == "__main__":
    import uvicorn
    logger.info(f"启动服务: http://{config.api_host}:{config.api_port}")
    uvicorn.run(app, host=config.api_host, port=config.api_port)

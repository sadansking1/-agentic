# RAG 智能客服问答系统

这是一个面向企业知识库场景的智能客服问答系统。项目基于 FastAPI、FAISS、LangChain 和 LangGraph 构建，支持文档上传、文档去重、结构化切块、向量检索、关键词检索、权限过滤、查询改写、答案校验和多轮对话历史摘要。

系统不是简单的“向量检索 + 大模型回答”，而是实现了一套可控的 Agentic RAG 流程：先判断是否需要检索，再召回知识库内容，评估检索质量，必要时改写查询重新检索，最后基于来源生成答案并校验答案是否被知识库支撑。

## 核心功能

- 多格式文档解析：支持 TXT、PDF、DOCX、Markdown、JSON。
- 文档去重：基于文件内容 MD5，避免重复上传同一份知识库资料。
- 结构化切块：Markdown 优先按标题切分，普通文本尝试识别章节标题，失败时降级为语义切分或递归字符切分。
- 向量知识库：使用 FAISS 存储向量索引，并支持本地持久化。
- 混合检索：结合 FAISS 向量召回和本地关键词召回，兼顾语义匹配和精确匹配。
- 元数据过滤：支持租户、部门、文档类型、业务域、标签、角色、权限等级、文档状态等过滤条件。
- Rerank 精排：使用 CrossEncoder 对候选文档重新排序，提高最终上下文质量。
- Agentic RAG：通过 route、retrieve、grade、rewrite、generate、verify 节点控制问答流程。
- 多轮对话：按 session 保存历史，并在历史过长时自动生成摘要。
- 管理后台：普通用户只负责提问，管理员通过 token 访问 `/admin` 上传和管理知识库。
- 评测脚本：支持通过 JSONL 问题集对 `/api/chat` 进行轻量评测。
- Docker 部署：提供 Dockerfile 和 docker-compose 配置。

## 技术栈

| 分类 | 技术 |
| --- | --- |
| Web 框架 | FastAPI、Uvicorn |
| RAG 框架 | LangChain、LangGraph |
| 向量数据库 | FAISS CPU |
| Embedding | Ollama `nomic-embed-text:latest` |
| 主 LLM | DeepSeek `deepseek-chat` |
| 备用 LLM | Ollama |
| 文档解析 | pypdf、python-docx |
| 文本切分 | LangChain Text Splitters、SemanticChunker |
| Rerank | sentence-transformers CrossEncoder |
| 测试/评测 | pytest、Playwright、requests |
| 部署 | Docker、docker-compose |
| 语言 | Python 3.11+ |

## 项目结构

```text
.
├── api.py                    # FastAPI 主应用，包含用户页面、管理后台和 REST API
├── agent_graph.py            # LangGraph 版 Agentic RAG 工作流
├── agentic_rag.py            # 不依赖 LangGraph 的备用 Agentic RAG 实现
├── hybrid_search.py          # 向量检索 + 关键词检索 + 元数据过滤 + rerank
├── vector_stores.py          # FAISS 向量库封装与持久化
├── document_chunker.py       # 文档结构识别、语义切分和递归切分
├── file_parser.py            # 文件解析与 MD5 去重
├── chat_history_manager.py   # 多 session 对话历史和历史摘要
├── service_factory.py        # Embedding 和 LLM 工厂，支持降级策略
├── config_data.py            # 系统配置
├── eval/
│   ├── run_eval.py           # 问答效果评测脚本
│   └── questions.example.jsonl
├── test_webapp.py            # Web 页面和接口测试
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

运行后会生成本地数据目录：

```text
data/
├── md5.txt                   # 已上传文件的 MD5 记录
├── chat_history.json         # 默认会话历史
├── sessions/                 # 多 session 会话历史
└── rag_app.log               # 日志文件
```

FAISS 索引路径由 `config_data.py` 中的 `faiss_index_path` 控制。为了规避 Windows 中文路径下 FAISS 写文件可能失败的问题，当前索引目录默认放在系统临时目录的 `rag_project/faiss_index` 下。

## 整体流程

### 1. 知识入库流程

1. 管理员访问 `/admin?token=管理员token`。
2. 上传文档到 `/api/upload`。
3. `FileParser` 根据扩展名解析文件内容。
4. 系统计算原始文件内容的 MD5，判断是否重复上传。
5. `document_chunker` 对解析后的文本进行切块，并尽量保留章节标题、标题路径等结构信息。
6. 系统为每个 chunk 补充元数据，例如文件名、租户、部门、业务域、权限等级、标签、版本、状态、chunk_id。
7. `EmbeddingFactory` 创建 embedding 模型，将 chunk 转成向量。
8. `VectorStoreService` 将 chunk、向量和元数据写入 FAISS。
9. FAISS 索引持久化到本地，MD5 写入 `data/md5.txt`。

数据流：

```text
上传文件
-> 文件解析
-> MD5 去重
-> 文本切块
-> chunk + metadata
-> Embedding 向量化
-> FAISS 写入并持久化
```

### 2. 用户问答流程

1. 用户通过首页或 `/api/chat` 提交问题。
2. 系统根据 `session_id` 读取历史对话。
3. 如果历史消息达到阈值，`ChatHistoryManager` 会调用 LLM 总结旧历史，只保留最近消息。
4. 系统根据请求参数构造检索过滤条件，例如租户、部门、业务域、角色和权限等级。
5. 如果启用 LangGraph，则进入 `AgentGraphRAGService` 工作流：
   - `route`：判断当前问题是否需要检索知识库。
   - `retrieve`：执行混合检索。
   - `grade`：判断检索结果是否足够回答问题。
   - `rewrite`：检索不足时改写查询并重新检索。
   - `generate`：基于 sources 生成答案。
   - `verify`：校验答案中的具体事实是否被 sources 支撑。
6. 如果 LangGraph 不可用，系统自动回退到 `AgenticRAGService`，保持相近的业务逻辑。
7. 最终返回答案、来源片段、改写后的查询、检索配置和 Agent 执行信息。
8. 用户问题和助手回答写入对应 session 的历史文件。

数据流：

```text
用户问题
-> 加载会话历史
-> 历史摘要
-> 路由判断
-> 查询改写
-> 向量召回 + 关键词召回
-> 元数据与权限过滤
-> 混合打分
-> rerank 精排
-> 检索结果评估
-> LLM 生成答案
-> 答案支撑性校验
-> 返回 answer + sources
-> 保存对话历史
```

## 检索设计

项目采用轻量级混合检索，不额外引入 Elasticsearch 或 Milvus：

- 向量检索负责语义相似问题，例如用户换一种说法提问时仍然能召回相关内容。
- 关键词检索负责精确匹配，例如政策名称、错误码、合同编号、章节标题等。
- 元数据过滤负责企业知识库场景中的租户隔离、部门范围、文档状态和访问权限控制。
- 混合分数由向量分数和关键词分数加权得到。
- reranker 对召回候选做二次排序，提升最终进入 prompt 的 sources 质量。

## Agentic RAG 设计

传统 RAG 容易遇到两个问题：检索结果不相关，以及模型基于不充分上下文编造答案。本项目通过受控 Agent 流程降低这些风险：

- `route` 节点避免问候、闲聊类问题也强行查库。
- `grade` 节点评估 sources 是否足够回答问题。
- `rewrite` 节点在召回不足时重写查询，提高二次召回质量。
- `generate` 节点要求知识库答案标注来源编号。
- `verify` 节点检查答案是否被 sources 支撑。
- 如果校验失败，系统会生成更保守的答案；仍然失败时，明确提示知识库信息不足。

## 配置说明

主要配置集中在 `config_data.py`：

```python
# Embedding
embedding_model = "ollama"
ollama_embedding_model = "nomic-embed-text:latest"
ollama_base_url = "http://127.0.0.1:11434"

# LLM
llm_type = "deepseek"
deepseek_model = "deepseek-chat"
fallback_llm_type = "ollama"
ollama_llm_model = "gemma2:2b"

# 检索
k = 5
retrieval_candidate_k = 20
rerank_top_k = 5
retrieval_score_threshold = 0.65
enable_query_rewrite = True
enable_reranker = True
enable_langgraph = True

# 会话历史
max_history_messages = 10
summary_threshold = 5
```

环境变量示例：

```bash
DEEPSEEK_API_KEY=your-deepseek-api-key
OPENAI_API_KEY=
DASHSCOPE_API_KEY=
OLLAMA_BASE_URL=http://127.0.0.1:11434
ADMIN_TOKEN=admin-token
```

不要把真实 API Key 提交到 GitHub。`.env.example` 建议只保留占位符。

## 安装与运行

### 1. 安装依赖

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 启动 Ollama

Embedding 默认依赖 Ollama：

```bash
ollama serve
ollama pull nomic-embed-text:latest
```

如果使用 Ollama 作为备用 LLM，还需要拉取配置中的备用模型：

```bash
ollama pull gemma2:2b
```

### 3. 配置环境变量

PowerShell 示例：

```powershell
$env:DEEPSEEK_API_KEY="your-deepseek-api-key"
$env:OLLAMA_BASE_URL="http://127.0.0.1:11434"
$env:ADMIN_TOKEN="admin-token"
```

### 4. 启动服务

```bash
python api.py
```

访问地址：

- 用户问答页：http://localhost:8001
- 管理后台：http://localhost:8001/admin?token=admin-token
- 健康检查：http://localhost:8001/health

### 5. Docker 部署

```bash
docker-compose up -d
```

Docker 模式下容器会通过 `host.docker.internal:11434` 访问宿主机 Ollama 服务。

## API 接口

### 对话

```http
POST /api/chat
Content-Type: application/json
```

请求示例：

```json
{
  "question": "公司的报销流程是什么？",
  "session_id": "user_001",
  "use_history": true,
  "tenant_id": "public",
  "department": "general",
  "user_roles": ["employee"],
  "user_access_level": "public"
}
```

响应示例：

```json
{
  "answer": "根据知识库资料，...",
  "sources": [
    {
      "source_id": "source 1",
      "content": "...",
      "source": "policy.md",
      "chunk_id": 1,
      "vector_score": 0.82,
      "keyword_score": 0.4,
      "hybrid_score": 0.67,
      "rerank_score": 0.91
    }
  ],
  "success": true,
  "message": "success",
  "rewritten_query": "公司报销流程",
  "knowledge_sufficient": true,
  "retrieval_info": {},
  "agent_info": {}
}
```

### 上传文档

```http
POST /api/upload
Content-Type: multipart/form-data
```

需要管理员 token。支持的表单字段包括：

- `file`：上传文件。
- `token`：管理员 token。
- `tenant_id`、`department`、`doc_type`、`business_domain`：业务元数据。
- `tags`、`allowed_roles`：标签和允许访问的角色。
- `access_level`：访问等级，支持 `public`、`internal`、`restricted`、`confidential`。
- `status`：文档状态，默认 `active`。

### 文档管理

```http
GET /api/documents?token=admin-token
DELETE /api/documents/id/{doc_id}?token=admin-token
DELETE /api/documents/all?token=admin-token
```

### 其他接口

```http
GET /api/stats
DELETE /api/history?session_id=default
GET /health
```

## 评测

启动服务后，可以运行轻量评测：

```bash
python eval/run_eval.py --base-url http://127.0.0.1:8001
```

也可以指定自己的问题集：

```bash
python eval/run_eval.py --questions eval/questions.example.jsonl
```

评测结果会输出通过率、来源命中率、关键词命中率和平均延迟，并生成 JSON 报告。

### Ragas 语义评测

如需评估 RAG 的语义质量，可以额外安装 Ragas 依赖：

```bash
pip install -r requirements-ragas.txt
```

配置评测模型后运行：

```powershell
$env:DEEPSEEK_API_KEY="your-deepseek-api-key"
python eval/run_ragas_eval.py --base-url http://127.0.0.1:8001
```

默认会评估：

- `faithfulness`：答案中的事实是否被召回上下文支撑，用来发现幻觉。
- `context_precision`：召回片段是否真正有助于回答问题，用来观察检索噪声和排序质量。

如果问题集中每条样本都提供 `reference` 字段，还可以运行：

```bash
python eval/run_ragas_eval.py --metrics faithfulness,context_precision,context_recall
```

`context_recall` 用来检查检索是否召回了回答所需的信息。评测报告会写入 `eval/reports/ragas_latest.json`，可用于对比不同 chunk 参数、top-k、rerank 或提示词改动前后的效果。

## 面试表述建议

可以这样概括项目亮点：

> 我做的是一个企业知识库智能客服系统。文档入库时会解析、去重、结构化切块、向量化并写入 FAISS；用户提问时，系统会结合会话历史和权限元数据做混合检索，再通过 LangGraph 控制 route、retrieve、grade、rewrite、generate、verify 等节点，尽量保证答案既能召回相关知识，又不会脱离来源编造。

重点可以展开：

- 为什么用混合检索：向量检索适合语义匹配，关键词检索适合编号、标题、专有名词等精确匹配。
- 为什么加 rerank：初筛召回数量较多，CrossEncoder 精排可以提升最终上下文质量。
- 为什么用 LangGraph：把 Agent 流程拆成确定节点，便于调试、观测和兜底。
- 为什么做答案校验：减少 RAG 系统常见的幻觉问题。
- 为什么做历史摘要：控制 prompt 长度，同时保留多轮对话上下文。

## 注意事项

- `.env`、真实密钥和本地数据目录不要提交到代码仓库。
- `.env.example` 只应保留占位符，例如 `DEEPSEEK_API_KEY=your-key`。
- 当前 `.gitignore` 中有 `!.env.example` 规则，表示 `.env.example` 是允许被提交的示例文件。
- 如果希望 `.env.example` 也不上传，需要删除这条反忽略规则，并确认该文件没有被 Git 跟踪。


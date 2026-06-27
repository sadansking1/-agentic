"""配置文件 - RAG智能客服系统"""

import os

CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(CONFIG_DIR, ".env"))
except ImportError:
    pass

# ==================== 基础配置 ====================
DEBUG = os.environ.get("DEBUG", "false").lower() in {"1", "true", "yes", "on"}
LOG_LEVEL = "INFO"

# ==================== 目录配置 ====================
# 使用项目目录下的子目录存储数据
base_dir = os.path.join(CONFIG_DIR, "data")

# 确保目录存在
try:
    os.makedirs(base_dir, exist_ok=True)
except PermissionError:
    # 如果项目目录也没有权限，使用临时目录
    base_dir = os.path.join(os.path.expandvars("%TEMP%"), "rag_project")
    os.makedirs(base_dir, exist_ok=True)

# FAISS 底层写文件在 Windows 中文路径下可能失败，索引单独放到纯英文临时目录。
faiss_base_dir = os.path.join(os.path.expandvars("%TEMP%"), "rag_project")
os.makedirs(faiss_base_dir, exist_ok=True)
faiss_index_path = os.path.join(faiss_base_dir, "faiss_index")

# 确保FAISS索引目录存在
os.makedirs(faiss_index_path, exist_ok=True)

# MD5去重文件路径
md5_path = os.path.join(base_dir, "md5.txt")

# 对话历史文件路径
history_file = os.path.join(base_dir, "chat_history.json")
sessions_dir = os.path.join(base_dir, "sessions")
os.makedirs(sessions_dir, exist_ok=True)

# 日志文件路径
log_file = os.path.join(base_dir, "rag_app.log")

# ==================== 文本分割配置 ====================
# 语义分割参数
semantic_breakpoint_type = "percentile"  # percentile / standard_deviation / interquartile
semantic_breakpoint_amount = 80  # 阈值（百分位/标准差倍数/四分位距倍数），越高断点越少
# 旧版固定长度分割（切换到语义分割后不再使用）
chunk_size = 512
chunk_overlap = 50
max_splitter_size = 1000000
separator = ["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "]

# ==================== 向量数据库配置 ====================
# FAISS 配置
k = 5  # 检索数量
retrieval_candidate_k = int(os.environ.get("RETRIEVAL_CANDIDATE_K", "20"))  # rerank 前召回候选数
rerank_top_k = int(os.environ.get("RERANK_TOP_K", str(k)))  # rerank 后返回数量
retrieval_score_threshold = float(os.environ.get("RETRIEVAL_SCORE_THRESHOLD", "0.65"))  # 严格相关性阈值
enable_query_rewrite = os.environ.get("ENABLE_QUERY_REWRITE", "true").lower() in {"1", "true", "yes", "on"}
enable_reranker = os.environ.get("ENABLE_RERANKER", "true").lower() in {"1", "true", "yes", "on"}
reranker_model = os.environ.get("RERANKER_MODEL", "BAAI/bge-reranker-base")
enable_langgraph = os.environ.get("ENABLE_LANGGRAPH", "true").lower() in {"1", "true", "yes", "on"}
agentic_max_rewrites = int(os.environ.get("AGENTIC_MAX_REWRITES", "2"))  # 检索不足时最多改写并重新检索次数
embedding_dimension = None  # 自动检测

# ==================== Embedding模型配置 ====================
# 可选: ollama, openai, dashscope
embedding_model = "ollama"

# Ollama Embedding配置
ollama_embedding_model = "nomic-embed-text:latest"
ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

# OpenAI Embedding配置（需设置环境变量）
openai_api_key = os.environ.get("OPENAI_API_KEY", "")
openai_embedding_model = "text-embedding-3-small"

# DashScope Embedding配置（需设置环境变量）
dashscope_api_key = os.environ.get("DASHSCOPE_API_KEY", "")
dashscope_embedding_model = "text-embedding-v4"

# ==================== LLM配置 ====================
# 主要LLM
llm_type = os.environ.get("LLM_TYPE", "deepseek")  # 可选: ollama, openai, dashscope, deepseek
ollama_llm_model = "gemma2:2b"
ollama_llm_temperature = 0.7
ollama_llm_max_tokens = 2048

# 备用LLM（降级使用）
fallback_llm_type = "ollama"  # 可选: ollama, openai, dashscope, None

# DeepSeek配置
deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY", "")
deepseek_model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
deepseek_temperature = float(os.environ.get("DEEPSEEK_TEMPERATURE", "0.7"))
deepseek_base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# OpenAI配置
openai_api_key = os.environ.get("OPENAI_API_KEY", "")
openai_model = "gpt-3.5-turbo"
openai_temperature = 0.7

# ==================== API配置 ====================
api_host = os.environ.get("API_HOST", "0.0.0.0")
api_port = int(os.environ.get("API_PORT", "8001"))
admin_token = os.environ.get("ADMIN_TOKEN", "admin-token")
allow_client_security_context = os.environ.get(
    "ALLOW_CLIENT_SECURITY_CONTEXT", "false"
).lower() in {"1", "true", "yes", "on"}
max_upload_bytes = int(os.environ.get("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
allow_dangerous_faiss_deserialization = os.environ.get(
    "ALLOW_DANGEROUS_FAISS_DESERIALIZATION", "false"
).lower() in {"1", "true", "yes", "on"}

# Lightweight hybrid retrieval defaults.
keyword_candidate_k = int(os.environ.get("KEYWORD_CANDIDATE_K", "20"))
hybrid_max_rerank_candidates = int(os.environ.get("HYBRID_MAX_RERANK_CANDIDATES", "30"))
hybrid_vector_weight = float(os.environ.get("HYBRID_VECTOR_WEIGHT", "0.65"))
hybrid_keyword_weight = float(os.environ.get("HYBRID_KEYWORD_WEIGHT", "0.35"))
hybrid_keyword_score_threshold = float(os.environ.get("HYBRID_KEYWORD_SCORE_THRESHOLD", "0.08"))

# Context budget defaults. Character budgets are used as a lightweight proxy
# for tokens so local models and API models can share the same controls.
context_sources_max_chars = int(os.environ.get("CONTEXT_SOURCES_MAX_CHARS", "4200"))
context_source_max_chars = int(os.environ.get("CONTEXT_SOURCE_MAX_CHARS", "900"))
context_history_max_chars = int(os.environ.get("CONTEXT_HISTORY_MAX_CHARS", "1600"))
context_grade_max_chars = int(os.environ.get("CONTEXT_GRADE_MAX_CHARS", "2200"))
context_verify_max_chars = int(os.environ.get("CONTEXT_VERIFY_MAX_CHARS", "2600"))

# ==================== 历史对话总结配置 ====================
max_history_messages = 10  # 保留的最大历史消息数
summary_threshold = 5  # 触发总结的对话轮数

# ==================== 合规审查配置 ====================
compliance_max_contract_chars = int(os.environ.get("COMPLIANCE_MAX_CONTRACT_CHARS", "15000"))
compliance_context_standards_max_chars = int(os.environ.get("COMPLIANCE_CONTEXT_STANDARDS_MAX_CHARS", "3000"))
compliance_max_findings_per_dimension = int(os.environ.get("COMPLIANCE_MAX_FINDINGS_PER_DIMENSION", "5"))
compliance_review_retrieval_k = int(os.environ.get("COMPLIANCE_REVIEW_RETRIEVAL_K", "8"))
compliance_review_score_threshold = float(os.environ.get("COMPLIANCE_REVIEW_SCORE_THRESHOLD", "0.55"))
compliance_report_dir = os.path.join(base_dir, "compliance_reports")
os.makedirs(compliance_report_dir, exist_ok=True)
compliance_max_saved_reports = int(os.environ.get("COMPLIANCE_MAX_SAVED_REPORTS", "20"))
compliance_max_upload_bytes = int(os.environ.get("COMPLIANCE_MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))
compliance_allowed_extensions = {".txt", ".pdf", ".docx", ".md", ".markdown", ".json"}
compliance_require_admin_for_text_review = os.environ.get(
    "COMPLIANCE_REQUIRE_ADMIN_FOR_TEXT_REVIEW", "false"
).lower() in {"1", "true", "yes", "on"}
compliance_followup_max_chars = int(os.environ.get("COMPLIANCE_FOLLOWUP_MAX_CHARS", "6000"))

# ==================== Streamlit 配置 (兼容旧版app_qa.py) ====================
page_title = "RAG智能问答系统"
page_icon = "🤖"
persist_directory = base_dir  # 兼容旧版引用

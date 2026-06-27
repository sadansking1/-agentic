# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a RAG (Retrieval-Augmented Generation) intelligent customer service system built with FastAPI, FAISS, LangChain, and LangGraph. It supports multi-format document upload, vector + keyword hybrid retrieval with reranking, an agentic RAG workflow (route → retrieve → grade → rewrite → generate → verify), multi-session chat history with automatic summarization, and a contract compliance review subsystem.

## Common Development Commands

### Run the Application

```bash
# Start Ollama (required for embeddings, and as LLM fallback)
ollama serve
ollama pull nomic-embed-text:latest     # embedding model (required)
ollama pull gemma2:2b                   # fallback LLM model (matches default config)

# Configure API key for the default LLM (DeepSeek)
# PowerShell: $env:DEEPSEEK_API_KEY="your-key"
# Bash: export DEEPSEEK_API_KEY="your-key"

# Run the FastAPI application
python api.py
```

Access points:
- User chat: http://localhost:8001
- Admin panel: http://localhost:8001/admin?token=admin-token
- Health check: http://localhost:8001/health

### Run Tests

```bash
# Each module has a self-contained test function runnable directly:
python vector_stores.py
python file_parser.py
python chat_history_manager.py
python service_factory.py

# Run the pytest-based tests (test_webapp.py requires the app to be running):
pytest test_webapp.py
pytest test_security_controls.py

# Run the evaluation suite (requires the app to be running):
python eval/run_eval.py --base-url http://127.0.0.1:8001

# Ragas semantic evaluation (requires optional deps):
pip install -r requirements-ragas.txt
python eval/run_ragas_eval.py --base-url http://127.0.0.1:8001

# Compliance review evaluation:
python eval/run_compliance_eval.py --base-url http://127.0.0.1:8001
```

### Install Dependencies

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### Docker Deployment

```bash
docker-compose up -d
# Container accesses host Ollama via host.docker.internal:11434
```

## Architecture

### Module Map

| Module | Role |
|---|---|
| [api.py](api.py) | FastAPI app with embedded HTML frontend, admin panel, and all REST endpoints |
| [config_data.py](config_data.py) | Central configuration — all tunables in one place |
| [vector_stores.py](vector_stores.py) | FAISS vector store wrapper with persistence, retrieval, and deletion-by-rebuild |
| [hybrid_search.py](hybrid_search.py) | Hybrid retrieval: vector + keyword scoring, metadata filtering, reranking orchestration |
| [agentic_rag.py](agentic_rag.py) | Agentic RAG workflow without LangGraph dependency (route→retrieve→grade→rewrite→generate→verify) |
| [agent_graph.py](agent_graph.py) | LangGraph StateGraph version of the same workflow; subclasses AgenticRAGService |
| [service_factory.py](service_factory.py) | Factory classes for Embedding and LLM with fallback chain |
| [file_parser.py](file_parser.py) | Multi-format file parsing (TXT, PDF, DOCX, MD, JSON) and MD5 deduplication |
| [document_chunker.py](document_chunker.py) | Section-aware text splitting: Markdown headings → plaintext headings → semantic chunking → recursive fallback |
| [chat_history_manager.py](chat_history_manager.py) | Per-session conversation history with LLM-driven summarization when message count exceeds threshold |
| [compliance_review.py](compliance_review.py) | Contract compliance review service — inherits AgenticRAGService, adds multi-dimension review with risk findings, source verification, and report generation |
| [compliance_api.py](compliance_api.py) | Compliance review REST API router (`/api/compliance/*`) — file upload review, text review, followup Q&A, report CRUD |

### Agentic RAG Workflow

Both `AgenticRAGService` and `AgentGraphRAGService` implement the same 6-node pipeline:

1. **Route** — Decide whether the question needs knowledge base retrieval at all (skips for greetings/chitchat)
2. **Retrieve** — Execute hybrid search via `HybridSearchService`
3. **Grade** — Judge whether retrieved documents are sufficient to answer the question
4. **Rewrite** — If grade fails, rewrite the query and loop back to retrieve (up to `agentic_max_rewrites` times)
5. **Generate** — Produce an answer grounded in sources, with source citations
6. **Verify** — Check that the answer's factual claims are supported by sources; if not, regenerate conservatively, then fall back to a "knowledge insufficient" response on second failure

The key difference: `agent_graph.py` uses LangGraph's `StateGraph` with typed state and conditional edges; `agentic_rag.py` is a plain Python loop. `api.py` tries LangGraph first and falls back to agentic-lite on failure.

### Compliance Review Architecture

`ComplianceReviewService` ([compliance_review.py](compliance_review.py)) extends `AgenticRAGService` and adds a multi-dimension contract review pipeline:

1. Extract contract metadata (parties, dates, amounts) via LLM
2. For each review dimension (breach, ip, confidentiality, payment, regulatory, dispute), retrieve relevant compliance standards from the knowledge base
3. Generate risk findings per dimension, each with severity (critical/high/medium/low), contract clause reference, standard reference, and recommendation
4. Verify each finding against retrieved sources; downgrade or discard unsupported claims
5. Compute an overall risk level (worst finding severity) and produce a structured report

Review dimensions are defined in `REVIEW_DIMENSIONS` with Chinese labels and targeted search queries for knowledge base retrieval. Reports are persisted as JSON files under `data/compliance_reports/`.

### Hybrid Search Design

`HybridSearchService.ranked_search()` combines two independent retrieval paths:

1. **Vector path** — FAISS similarity search with relevance scores, filtered by `retrieval_score_threshold`
2. **Keyword path** — Token-based exact/substring matching against all documents, with a lower `hybrid_keyword_score_threshold`

Both paths independently apply metadata filters (tenant, department, doc_type, business_domain, tags, user_roles, access_level, status, effective/expire dates). Candidates from both paths are merged, scored with `hybrid_vector_weight` and `hybrid_keyword_weight`, then optionally reranked via `sentence-transformers CrossEncoder`. The top `rerank_top_k` results are returned.

### Key Architectural Patterns

**Admin token auth**: All document-management and compliance endpoints call `require_admin_request()`, which checks `token` form field → `?token=` query param → `X-Admin-Token` header → `rag_admin_token` cookie. The token is set via `ADMIN_TOKEN` env var or defaults to `"admin-token"`.

**Security model — retrieval filter trust**: The `build_retrieval_filters()` function in [api.py](api.py) takes a `trusted_security_context` parameter. When `False` (default for unauthenticated clients), all security-sensitive fields (`tenant_id`, `user_roles`, `user_access_level`, `include_public`) are forced to `public`-level values regardless of what the client sends. Only when `allow_client_security_context` is enabled in config AND the request passes admin auth does `trusted_security_context` become `True`, preserving the client-supplied values. This prevents unauthorized users from escalating access via request parameters.

**Document deletion rebuilds the index**: `delete_document_by_doc_id()` filters out matching chunks from all documents, rebuilds the FAISS index from the remaining ones, and saves. This is O(n) per delete — acceptable for moderate document counts.

**FAISS path on Windows**: FAISS index files are stored in `%TEMP%/rag_project/faiss_index/` (not the project `data/` directory) to avoid encoding issues with Chinese characters in file paths. Other data (MD5, history, logs, compliance reports) lives in `./data/`.

**Embedding as init document**: An "init document" with `source: "init"` is always present in the FAISS index (used to bootstrap an empty index). All retrieval methods filter it out.

## API Endpoints

### Chat & Knowledge Base

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/chat` | None | Main chat endpoint with full agentic RAG pipeline |
| POST | `/api/upload` | Admin | Upload document to knowledge base |
| GET | `/api/documents` | Admin | List all documents (aggregated from chunks) |
| DELETE | `/api/documents/id/{doc_id}` | Admin | Delete a document and rebuild index |
| DELETE | `/api/documents/all` | Admin | Clear entire knowledge base |
| GET | `/api/stats` | None | Document count, model info, history stats |
| DELETE | `/api/history` | Admin | Clear chat history for a session |
| GET | `/health` | None | Health check with service status |

### Compliance Review

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/api/compliance/dimensions` | None | List available review dimensions |
| POST | `/api/compliance/review` | Admin | Upload contract file for compliance review |
| POST | `/api/compliance/review-text` | Configurable | Submit contract text for compliance review |
| POST | `/api/compliance/followup` | Admin | Ask follow-up questions on a saved report |
| GET | `/api/compliance/report/{review_id}` | Admin | Retrieve a saved compliance report |
| GET | `/api/compliance/reports` | Admin | List all saved compliance reports |
| DELETE | `/api/compliance/report/{review_id}` | Admin | Delete a saved compliance report |

The `ChatRequest` model supports rich filtering: `tenant_id`, `department`, `doc_type`, `business_domain`, `tags`, `user_roles`, `user_access_level`, `include_public`, and `status`. These map directly to `HybridSearchService._metadata_matches()`. **All security-sensitive filter fields are ignored unless the request is from an authenticated admin with `allow_client_security_context` enabled** — unauthenticated clients are always scoped to `public`.

## Configuration (config_data.py)

### LLM & Embedding
- `llm_type = "deepseek"` — primary LLM (also: ollama, openai, dashscope)
- `fallback_llm_type = "ollama"` — fallback LLM when primary fails
- `embedding_model = "ollama"` — embedding provider (also: openai, dashscope)
- `deepseek_base_url = "https://api.deepseek.com"` — DeepSeek uses OpenAI-compatible API via `langchain-openai`

### Retrieval & Reranking
- `k = 5` — final number of documents returned
- `retrieval_candidate_k = 20` — vector recall pool size before filtering
- `rerank_top_k = 5` — documents kept after reranking
- `retrieval_score_threshold = 0.65` — minimum vector score to be considered
- `enable_reranker = True` — whether to use CrossEncoder reranking
- `reranker_model = "BAAI/bge-reranker-base"`

### Hybrid Search
- `keyword_candidate_k = 20` — keyword recall pool size
- `hybrid_max_rerank_candidates = 30` — max candidates entering reranker
- `hybrid_vector_weight = 0.65`, `hybrid_keyword_weight = 0.35` — scoring weights
- `hybrid_keyword_score_threshold = 0.08` — minimum keyword score

### Agentic RAG
- `enable_langgraph = True` — try LangGraph workflow first
- `enable_query_rewrite = True` — rewrite query before retrieval
- `agentic_max_rewrites = 2` — max query rewrites when retrieval is insufficient

### Context Budgets (character-based token proxies)
- `context_sources_max_chars = 4200` — total source context in generation prompt
- `context_source_max_chars = 900` — max per-source content
- `context_history_max_chars = 1600` — history text in prompt
- `context_grade_max_chars = 2200` — source text in grader prompt
- `context_verify_max_chars = 2600` — source text in verifier prompt

### Text Splitting
- `semantic_breakpoint_type = "percentile"` — semantic chunker threshold type
- `semantic_breakpoint_amount = 80` — threshold value (higher = fewer breakpoints)
- `chunk_size = 512`, `chunk_overlap = 50` — fallback recursive splitter params

### History
- `max_history_messages = 10`, `summary_threshold = 5`

### Compliance Review
- `compliance_max_contract_chars = 15000` — max contract text length processed
- `compliance_context_standards_max_chars = 3000` — max standards context per dimension
- `compliance_max_findings_per_dimension = 5` — max risk findings per dimension
- `compliance_review_retrieval_k = 8` — documents retrieved per review dimension
- `compliance_review_score_threshold = 0.55` — lower threshold for compliance retrieval (broader recall)
- `compliance_max_upload_bytes = 15MB` — max contract file upload size
- `compliance_allowed_extensions = {.txt, .pdf, .docx, .md, .markdown, .json}`
- `compliance_require_admin_for_text_review = True` — whether text review also needs admin token
- `compliance_report_dir` — `data/compliance_reports/`

### Security
- `allow_client_security_context = False` — when False, all chat requests are forced to `public` tenant/access_level regardless of client-supplied values
- `allow_dangerous_faiss_deserialization = False` — must be explicitly enabled to load persisted FAISS indexes

## Environment Variables

| Variable | Purpose |
|---|---|
| `DEEPSEEK_API_KEY` | DeepSeek API key (primary LLM default) |
| `OPENAI_API_KEY` | OpenAI API key (fallback LLM/embedding) |
| `DASHSCOPE_API_KEY` | Alibaba DashScope (fallback LLM/embedding) |
| `OLLAMA_BASE_URL` | Override Ollama server URL (default: http://127.0.0.1:11434) |
| `ADMIN_TOKEN` | Admin authentication token (default: `admin-token`) |
| `API_HOST` / `API_PORT` | Bind address (default: 0.0.0.0:8001) |
| `ALLOW_CLIENT_SECURITY_CONTEXT` | Allow authenticated clients to set their own tenant/access-level filters (`true`/`false`) |
| `ALLOW_DANGEROUS_FAISS_DESERIALIZATION` | Enable FAISS index loading (`true`/`false`) |
| `MAX_UPLOAD_BYTES` | Max file upload size in bytes (default: 15MB) |
| `ENABLE_LANGGRAPH` | Toggle LangGraph workflow (`true`/`false`) |
| `ENABLE_QUERY_REWRITE` | Toggle query rewriting |
| `ENABLE_RERANKER` | Toggle CrossEncoder reranking |
| `RERANKER_MODEL` | CrossEncoder model name (default: `BAAI/bge-reranker-base`) |
| `RETRIEVAL_CANDIDATE_K` | Override vector recall pool size |
| `RERANK_TOP_K` | Override post-rerank document count |
| `RETRIEVAL_SCORE_THRESHOLD` | Override minimum vector score |
| `AGENTIC_MAX_REWRITES` | Max query rewrite iterations (default: 2) |
| `KEYWORD_CANDIDATE_K` | Keyword recall pool size (default: 20) |
| `HYBRID_MAX_RERANK_CANDIDATES` | Max candidates entering reranker (default: 30) |
| `HYBRID_VECTOR_WEIGHT` / `HYBRID_KEYWORD_WEIGHT` | Hybrid score weights |
| `HYBRID_KEYWORD_SCORE_THRESHOLD` | Minimum keyword score (default: 0.08) |
| `CONTEXT_SOURCES_MAX_CHARS` / `CONTEXT_SOURCE_MAX_CHARS` | Context budget overrides |
| `CONTEXT_HISTORY_MAX_CHARS` / `CONTEXT_GRADE_MAX_CHARS` / `CONTEXT_VERIFY_MAX_CHARS` | Context budget overrides |
| `COMPLIANCE_MAX_CONTRACT_CHARS` / `COMPLIANCE_CONTEXT_STANDARDS_MAX_CHARS` | Compliance context budgets |
| `COMPLIANCE_REVIEW_RETRIEVAL_K` / `COMPLIANCE_REVIEW_SCORE_THRESHOLD` | Compliance retrieval tuning |
| `COMPLIANCE_REQUIRE_ADMIN_FOR_TEXT_REVIEW` | Whether text review endpoints need admin auth |
| `DEBUG` | Enable debug logging (`true`/`false`) |

## Data Storage

All data stored in `./data/`:
- `faiss_index/` — actually at `%TEMP%/rag_project/faiss_index/` on Windows (avoids CJK path issues)
- `chat_history.json` — default session history
- `sessions/` — per-session chat history files
- `md5.txt` — uploaded file MD5 hashes for deduplication
- `rag_app.log` — application logs
- `compliance_reports/` — saved compliance review reports (JSON)

## Important Implementation Details

### LLM Fallback Chain

```
primary (config.llm_type) → fallback (config.fallback_llm_type) → Ollama (always last)
```

Each creation step is wrapped in try/except; the factory tests connectivity with a 10-second timeout before returning the LLM.

### FAISS Deserialization

The code uses `allow_dangerous_deserialization=True` when loading FAISS indexes. This is required for persisted indexes. The data directory should be secured — never load indexes from untrusted sources. This is gated behind the `ALLOW_DANGEROUS_FAISS_DESERIALIZATION` env var.

### Security: Retrieval Filter Enforcement

`build_retrieval_filters()` in [api.py](api.py) implements a hard security boundary: when `trusted_security_context` is `False` (the default for all unauthenticated chat requests), the function ignores all client-supplied `tenant_id`, `user_roles`, `user_access_level`, and `include_public` values, forcing them to `"public"`, `[]`, `"public"`, and `True` respectively. This means a malicious client cannot access another tenant's documents or elevate their access level by modifying request parameters. Admin-authenticated requests with `allow_client_security_context=True` can opt into trusted mode.

### Compliance Review Service Inheritance

`ComplianceReviewService` extends `AgenticRAGService` and reuses its `_invoke_json()`, `_parse_json_object()`, `_format_sources()`, `_truncate_text()`, and `KnowledgeBaseSearchTool`. Each review dimension independently retrieves standards from the knowledge base using dimension-specific search queries defined in `REVIEW_DIMENSIONS`. Findings are verified against sources and unsupported claims are downgraded or discarded.

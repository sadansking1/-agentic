const boot = window.__COMPLIANCE_BOOTSTRAP__ || {};
const state = {
    adminToken: boot.adminToken || "",
    stats: boot.stats || {},
    dimensions: boot.dimensions || [],
    limits: boot.limits || {},
    selectedFile: null,
    selectedDimensions: new Set((boot.dimensions || []).map((item) => item.key)),
    currentReport: null,
    activeTab: "findings",
    inputMode: "file",
    assistantMessages: [],
    busy: false,
};

const riskLabels = {
    critical: "重大风险",
    high: "高风险",
    medium: "中风险",
    low: "低风险",
    pass: "通过",
};

const severityRank = { critical: 4, high: 3, medium: 2, low: 1 };

function $(selector) {
    return document.querySelector(selector);
}

function escapeHtml(value) {
    const div = document.createElement("div");
    div.textContent = value == null ? "" : String(value);
    return div.innerHTML;
}

function formatSize(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function dimensionLabel(key) {
    const item = state.dimensions.find((dim) => dim.key === key);
    return item ? item.label : key;
}

function toast(message) {
    const node = $("#toast");
    node.textContent = message;
    node.classList.add("show");
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => node.classList.remove("show"), 2600);
}

function setBusy(busy, label = "正在审查合同") {
    state.busy = busy;
    $("#reviewBtn").disabled = busy;
    $("#progressPanel").classList.toggle("show", busy);
    $("#progressLabel").textContent = label;
    if (!busy) return;
    const stages = ["解析合同结构", "检索标准库", "逐维度识别风险", "校验证据来源", "生成审查报告"];
    let index = 0;
    clearInterval(setBusy.timer);
    setBusy.timer = setInterval(() => {
        index = (index + 1) % stages.length;
        $("#progressLabel").textContent = stages[index];
    }, 2200);
}

function renderShell() {
    document.title = "AI 合同合规审查助手";
    $("#app").innerHTML = `
        <div class="app-shell">
            <header class="topbar">
                <div class="brand">
                    <h1 class="brand-title"><span class="brand-mark">AI</span>合同合规审查助手</h1>
                    <p class="brand-subtitle">合同上传、风险识别、证据追踪、条款改写，一站式完成审查初筛</p>
                </div>
                <div class="top-actions">
                    <div class="metric"><span>知识库片段</span><strong>${escapeHtml(state.stats.document_count ?? 0)}</strong></div>
                    <div class="metric"><span>审查模型</span><strong>${escapeHtml(state.stats.model_name || "LLM")}</strong></div>
                    <button class="btn secondary" id="historyRefreshBtn" type="button">刷新历史</button>
                </div>
            </header>
            <main class="layout">
                <aside class="left-rail">
                    ${renderTaskPanel()}
                </aside>
                <section class="workspace" id="workspace">
                    ${renderEmptyState()}
                </section>
                <aside class="right-rail">
                    ${renderRightRail()}
                </aside>
            </main>
        </div>
        <div class="toast" id="toast"></div>
    `;
    bindEvents();
    renderDimensions();
    loadHistory();
}

function renderTaskPanel() {
    return `
        <div class="panel">
            <div class="panel-body">
                <div class="section-title">
                    <h2>审查任务</h2>
                    <small>单文件最大 ${escapeHtml(state.limits.maxUploadMB || 15)} MB</small>
                </div>
                <div class="tabs" style="margin-top:0">
                    <button class="tab active" data-mode="file" type="button">上传合同</button>
                    <button class="tab" data-mode="text" type="button">粘贴文本</button>
                </div>
                <div id="fileMode">
                    <label class="upload-zone" id="uploadZone">
                        <input id="fileInput" type="file" accept=".txt,.pdf,.docx,.md,.markdown,.json">
                        <span class="upload-copy">
                            <strong>选择或拖入合同文件</strong>
                            <span>支持 TXT、PDF、DOCX、Markdown、JSON。文件仅发送到本地后端审查。</span>
                        </span>
                    </label>
                    <div class="file-chip" id="fileChip">
                        <strong id="fileName"></strong>
                        <span id="fileMeta"></span>
                    </div>
                </div>
                <div id="textMode" style="display:none">
                    <div class="field">
                        <label for="contractName">合同名称</label>
                        <input id="contractName" value="文本提交合同">
                    </div>
                    <div class="field" style="margin-top:10px">
                        <label for="contractText">合同全文</label>
                        <textarea id="contractText" placeholder="在这里粘贴合同正文，系统会按所选维度执行审查。"></textarea>
                    </div>
                </div>
                <div class="field-grid" style="margin-top:14px">
                    <div class="field">
                        <label for="contractType">合同类型</label>
                        <select id="contractType">
                            <option value="general">通用合同</option>
                            <option value="purchase">采购合同</option>
                            <option value="sales">销售合同</option>
                            <option value="service">服务协议</option>
                            <option value="nda">保密协议</option>
                        </select>
                    </div>
                    <div class="field">
                        <label for="department">部门</label>
                        <input id="department" value="legal">
                    </div>
                </div>
            </div>
        </div>
        <div class="panel">
            <div class="panel-body">
                <div class="section-title">
                    <h3>审查维度</h3>
                    <button class="btn ghost" id="toggleDimsBtn" type="button">全选/取消</button>
                </div>
                <div class="dimensions" id="dimensions"></div>
                <div class="button-row">
                    <button class="btn full" id="reviewBtn" type="button">开始审查</button>
                </div>
                <div class="progress-panel" id="progressPanel">
                    <div class="progress-copy">
                        <span id="progressLabel">正在审查合同</span>
                        <span>Agentic RAG</span>
                    </div>
                    <div class="progress-track"><div class="progress-bar"></div></div>
                </div>
            </div>
        </div>
    `;
}

function renderRightRail() {
    return `
        <div class="panel">
            <div class="panel-body">
                <div class="section-title">
                    <h3>审查历史</h3>
                    <small id="historyCount">0 条</small>
                </div>
                <div class="history-list" id="historyList">
                    <div class="history-item"><span>正在加载历史报告...</span></div>
                </div>
            </div>
        </div>
        <div class="panel">
            <div class="panel-body">
                <div class="section-title">
                    <h3>报告追问</h3>
                    <small>基于当前报告</small>
                </div>
                <div class="assistant-thread" id="assistantThread">
                    <div class="message assistant">生成审查报告后，可以继续问：“帮我重写付款条款”或“最高风险项优先改哪里”。</div>
                </div>
                <div class="field" style="margin-top:10px">
                    <textarea id="followupInput" placeholder="输入针对当前报告的追问"></textarea>
                </div>
                <div class="button-row">
                    <button class="btn full" id="followupBtn" type="button">发送追问</button>
                </div>
            </div>
        </div>
    `;
}

function renderEmptyState() {
    return `
        <div class="empty-state">
            <div>
                <span class="empty-mark">§</span>
                <h2>创建第一份合同审查报告</h2>
                <p>上传合同并选择审查维度后，系统会检索合规标准库，输出风险等级、问题条款、依据来源和可执行修改建议。</p>
            </div>
        </div>
    `;
}

function renderDimensions() {
    const container = $("#dimensions");
    container.innerHTML = state.dimensions.map((dim) => `
        <label class="dimension selected" data-dim="${escapeHtml(dim.key)}">
            <input type="checkbox" value="${escapeHtml(dim.key)}" checked>
            <span>
                <strong>${escapeHtml(dim.label)}</strong>
                <span>${escapeHtml(dim.description)}</span>
            </span>
        </label>
    `).join("");
}

function bindEvents() {
    $("#historyRefreshBtn").addEventListener("click", loadHistory);
    $("#reviewBtn").addEventListener("click", startReview);
    $("#toggleDimsBtn").addEventListener("click", toggleDimensions);
    $("#followupBtn").addEventListener("click", sendFollowup);

    document.querySelectorAll("[data-mode]").forEach((button) => {
        button.addEventListener("click", () => setInputMode(button.dataset.mode));
    });

    $("#fileInput").addEventListener("change", (event) => selectFile(event.target.files[0]));

    const zone = $("#uploadZone");
    ["dragenter", "dragover"].forEach((name) => {
        zone.addEventListener(name, (event) => {
            event.preventDefault();
            zone.classList.add("dragging");
        });
    });
    ["dragleave", "drop"].forEach((name) => {
        zone.addEventListener(name, (event) => {
            event.preventDefault();
            zone.classList.remove("dragging");
        });
    });
    zone.addEventListener("drop", (event) => {
        const file = event.dataTransfer.files[0];
        if (file) selectFile(file);
    });

    $("#dimensions").addEventListener("change", (event) => {
        if (event.target.type !== "checkbox") return;
        const label = event.target.closest(".dimension");
        label.classList.toggle("selected", event.target.checked);
        if (event.target.checked) state.selectedDimensions.add(event.target.value);
        else state.selectedDimensions.delete(event.target.value);
    });
}

function setInputMode(mode) {
    state.inputMode = mode;
    document.querySelectorAll("[data-mode]").forEach((button) => {
        button.classList.toggle("active", button.dataset.mode === mode);
    });
    $("#fileMode").style.display = mode === "file" ? "" : "none";
    $("#textMode").style.display = mode === "text" ? "" : "none";
}

function selectFile(file) {
    const maxBytes = Number(state.limits.maxUploadMB || 15) * 1024 * 1024;
    if (file.size > maxBytes) {
        toast(`文件过大，最大支持 ${state.limits.maxUploadMB || 15} MB`);
        return;
    }
    state.selectedFile = file;
    $("#fileName").textContent = file.name;
    $("#fileMeta").textContent = `${formatSize(file.size)} · 等待审查`;
    $("#fileChip").classList.add("show");
}

function toggleDimensions() {
    const allSelected = state.selectedDimensions.size === state.dimensions.length;
    state.selectedDimensions = new Set(allSelected ? [] : state.dimensions.map((dim) => dim.key));
    document.querySelectorAll("#dimensions input").forEach((input) => {
        input.checked = !allSelected;
        input.closest(".dimension").classList.toggle("selected", !allSelected);
    });
}

function getSelectedDimensions() {
    return Array.from(state.selectedDimensions);
}

async function startReview() {
    const dimensions = getSelectedDimensions();
    if (!dimensions.length) {
        toast("请至少选择一个审查维度");
        return;
    }

    setBusy(true, "准备审查任务");
    try {
        const contractType = $("#contractType").value;
        const department = $("#department").value.trim() || "legal";
        let data;

        if (state.inputMode === "file") {
            if (!state.selectedFile) {
                toast("请先选择合同文件");
                return;
            }
            const form = new FormData();
            form.append("file", state.selectedFile);
            form.append("dimensions", dimensions.join(","));
            form.append("token", state.adminToken);
            form.append("tenant_id", "public");
            form.append("department", department);
            form.append("business_domain", contractType);
            data = await requestJson("/api/compliance/review", { method: "POST", body: form });
        } else {
            const contractText = $("#contractText").value.trim();
            if (!contractText) {
                toast("请粘贴合同正文");
                return;
            }
            data = await requestJson("/api/compliance/review-text", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    contract_text: contractText,
                    contract_name: $("#contractName").value.trim() || "文本提交合同",
                    dimensions,
                    token: state.adminToken,
                    tenant_id: "public",
                    department,
                    business_domain: contractType,
                }),
            });
        }

        state.currentReport = data;
        state.activeTab = "findings";
        state.assistantMessages = [];
        renderReport(data);
        renderAssistantThread();
        toast("审查报告已生成");
        await loadHistory();
    } catch (error) {
        toast(error.message || "审查失败");
    } finally {
        clearInterval(setBusy.timer);
        setBusy(false);
    }
}

async function requestJson(url, options = {}) {
    const response = await fetch(url, options);
    let payload = {};
    try {
        payload = await response.json();
    } catch (error) {
        payload = {};
    }
    if (!response.ok) {
        throw new Error(payload.detail || payload.message || `请求失败：${response.status}`);
    }
    return payload;
}

function renderReport(report) {
    const findings = normalizeFindings(report.findings || []);
    const counts = countSeverities(findings);
    const risk = report.overall_risk_level || "pass";
    $("#workspace").innerHTML = `
        <div class="report-topline">
            <div>
                <h2>${escapeHtml(report.contract_name || "合同审查报告")}</h2>
                <div class="report-meta">
                    <span>报告 ID：${escapeHtml(report.review_id || "未保存")}</span>
                    <span>审查维度：${(report.dimensions_reviewed || []).map(dimensionLabel).join("、") || "未指定"}</span>
                    <span>AI 辅助审查，需人工复核</span>
                </div>
            </div>
            <div class="risk-pill risk-${escapeHtml(risk)}">${escapeHtml(report.overall_risk_label || riskLabels[risk] || risk)}</div>
        </div>
        <div class="stats-grid">
            <div class="stat-tile"><span>风险发现</span><strong>${findings.length}</strong></div>
            <div class="stat-tile"><span>高危以上</span><strong>${counts.critical + counts.high}</strong></div>
            <div class="stat-tile"><span>缺失条款</span><strong>${(report.missing_clauses || []).length}</strong></div>
            <div class="stat-tile"><span>证据来源</span><strong>${(report.sources || []).length}</strong></div>
        </div>
        <div class="tabs">
            <button class="tab ${state.activeTab === "findings" ? "active" : ""}" data-report-tab="findings" type="button">风险发现</button>
            <button class="tab ${state.activeTab === "summary" ? "active" : ""}" data-report-tab="summary" type="button">审查摘要</button>
            <button class="tab ${state.activeTab === "sources" ? "active" : ""}" data-report-tab="sources" type="button">证据来源</button>
            <button class="tab ${state.activeTab === "export" ? "active" : ""}" data-report-tab="export" type="button">导出</button>
        </div>
        <div id="reportTabBody">${renderReportTab(report, findings)}</div>
    `;
    document.querySelectorAll("[data-report-tab]").forEach((button) => {
        button.addEventListener("click", () => {
            state.activeTab = button.dataset.reportTab;
            renderReport(state.currentReport);
        });
    });
}

function renderReportTab(report, findings) {
    if (state.activeTab === "summary") {
        return `
            <div class="summary">${escapeHtml(report.summary || "暂无摘要。")}</div>
            ${renderMissingClauses(report.missing_clauses || [])}
        `;
    }
    if (state.activeTab === "sources") {
        return renderSources(report.sources || []);
    }
    if (state.activeTab === "export") {
        return `
            <div class="summary">可以导出 JSON 结构化报告，也可以复制 Markdown 摘要用于归档、发给法务或进入人工复核流程。</div>
            <div class="button-row">
                <button class="btn" type="button" onclick="downloadJson()">下载 JSON</button>
                <button class="btn secondary" type="button" onclick="copyMarkdown()">复制 Markdown</button>
            </div>
        `;
    }
    return renderFindings(findings);
}

function normalizeFindings(findings) {
    return findings.map((item) => ({
        ...item,
        dimension_label: item.dimension_label || dimensionLabel(item.dimension),
        severity_label: item.severity_label || riskLabels[item.severity] || item.severity || "风险",
    })).sort((a, b) => (severityRank[b.severity] || 0) - (severityRank[a.severity] || 0));
}

function countSeverities(findings) {
    return findings.reduce((acc, item) => {
        acc[item.severity] = (acc[item.severity] || 0) + 1;
        return acc;
    }, { critical: 0, high: 0, medium: 0, low: 0 });
}

function renderFindings(findings) {
    if (!findings.length) {
        return `<div class="summary">所选维度内未发现明显风险。建议仍由法务或业务负责人复核关键条款。</div>`;
    }
    return `
        <div class="finding-list">
            ${findings.map((finding) => `
                <article class="finding-card ${escapeHtml(finding.severity || "medium")}">
                    <div class="finding-head">
                        <span class="severity ${escapeHtml(finding.severity || "medium")}">${escapeHtml(finding.severity_label)}</span>
                        <span class="dim-label">${escapeHtml(finding.dimension_label)}</span>
                        <span class="source-id">${escapeHtml(finding.source_citation || "未标注来源")}</span>
                    </div>
                    <h3>${escapeHtml(finding.title || "未命名风险")}</h3>
                    <p>${escapeHtml(finding.description || "")}</p>
                    <div class="evidence-grid">
                        <div class="evidence"><span>合同原文</span><p>${escapeHtml(finding.contract_clause || "未定位具体条款")}</p></div>
                        <div class="evidence"><span>审查依据</span><p>${escapeHtml(finding.standard_reference || "未提供依据")}</p></div>
                    </div>
                    <div class="recommendation"><p><strong>修改建议：</strong>${escapeHtml(finding.recommendation || "建议人工复核并补充标准条款。")}</p></div>
                </article>
            `).join("")}
        </div>
    `;
}

function renderMissingClauses(items) {
    if (!items.length) return "";
    return `
        <div class="summary" style="margin-top:12px">
            <strong>缺失条款提醒</strong>
            <ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
        </div>
    `;
}

function renderSources(sources) {
    if (!sources.length) {
        return `<div class="summary">当前报告没有返回可展示的来源片段。请确认合规标准库已经入库。</div>`;
    }
    return `
        <div class="source-list">
            ${sources.map((source, index) => `
                <article class="source-card">
                    <div class="finding-head">
                        <span class="source-id">source ${index + 1}</span>
                        <span class="dim-label">${escapeHtml(source.source || "未知来源")}</span>
                    </div>
                    <p>${escapeHtml(source.content || "")}</p>
                </article>
            `).join("")}
        </div>
    `;
}

async function loadHistory() {
    try {
        const data = await requestJson(`/api/compliance/reports?token=${encodeURIComponent(state.adminToken)}`);
        const reports = data.reports || [];
        $("#historyCount").textContent = `${reports.length} 条`;
        $("#historyList").innerHTML = reports.length ? reports.map((report) => `
            <button class="history-item" type="button" data-review-id="${escapeHtml(report.review_id)}">
                <strong>${escapeHtml(report.contract_name || "未命名合同")}</strong>
                <span>${escapeHtml(report.overall_risk_label || report.overall_risk_level || "未知")} · ${report.findings_count || 0} 条发现</span>
                <span>${escapeHtml((report.created_at || "").replace("T", " ").slice(0, 19))}</span>
            </button>
        `).join("") : `<div class="history-item"><span>暂无历史报告</span></div>`;
        document.querySelectorAll("[data-review-id]").forEach((button) => {
            button.addEventListener("click", () => loadReport(button.dataset.reviewId));
        });
    } catch (error) {
        $("#historyList").innerHTML = `<div class="history-item"><span>历史报告加载失败</span></div>`;
    }
}

async function loadReport(reviewId) {
    try {
        const data = await requestJson(`/api/compliance/report/${encodeURIComponent(reviewId)}?token=${encodeURIComponent(state.adminToken)}`);
        state.currentReport = data.report;
        state.activeTab = "findings";
        state.assistantMessages = [];
        renderReport(state.currentReport);
        renderAssistantThread();
        toast("历史报告已加载");
    } catch (error) {
        toast(error.message || "报告加载失败");
    }
}

async function sendFollowup() {
    const input = $("#followupInput");
    const question = input.value.trim();
    if (!state.currentReport) {
        toast("请先生成或打开一份报告");
        return;
    }
    if (!question) {
        toast("请输入追问内容");
        return;
    }
    state.assistantMessages.push({ role: "user", content: question });
    input.value = "";
    renderAssistantThread(true);
    try {
        const data = await requestJson("/api/compliance/followup", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                question,
                review_id: state.currentReport.review_id || undefined,
                report: state.currentReport.review_id ? undefined : state.currentReport,
                token: state.adminToken,
            }),
        });
        state.assistantMessages.push({ role: "assistant", content: data.answer || "没有生成可用回答。" });
    } catch (error) {
        state.assistantMessages.push({ role: "assistant", content: error.message || "追问失败，请稍后重试。" });
    }
    renderAssistantThread();
}

function renderAssistantThread(loading = false) {
    const base = state.assistantMessages.length ? "" : `<div class="message assistant">生成审查报告后，可以继续问：“帮我重写付款条款”或“最高风险项优先改哪里”。</div>`;
    $("#assistantThread").innerHTML = base + state.assistantMessages.map((message) => `
        <div class="message ${message.role === "user" ? "user" : "assistant"}">${escapeHtml(message.content)}</div>
    `).join("") + (loading ? `<div class="message assistant">正在基于报告分析...</div>` : "");
}

window.downloadJson = function downloadJson() {
    if (!state.currentReport) return;
    const blob = new Blob([JSON.stringify(state.currentReport, null, 2)], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${state.currentReport.contract_name || "compliance-report"}.json`;
    link.click();
    URL.revokeObjectURL(url);
};

window.copyMarkdown = async function copyMarkdown() {
    if (!state.currentReport) return;
    const report = state.currentReport;
    const findings = normalizeFindings(report.findings || []);
    const lines = [
        `# ${report.contract_name || "合同审查报告"}`,
        "",
        `整体风险：${report.overall_risk_label || riskLabels[report.overall_risk_level] || report.overall_risk_level}`,
        "",
        "## 摘要",
        report.summary || "暂无摘要",
        "",
        "## 风险发现",
        ...findings.map((item, index) => `${index + 1}. [${item.severity_label}] ${item.title} - ${item.recommendation || ""}`),
        "",
        "## 缺失条款",
        ...(report.missing_clauses || []).map((item) => `- ${item}`),
        "",
        "> AI 辅助审查结果不构成正式法律意见，请由专业人员复核。",
    ];
    await navigator.clipboard.writeText(lines.join("\n"));
    toast("Markdown 报告已复制");
};

renderShell();

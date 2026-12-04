const state = {
  history: [],
  provider: sessionStorage.getItem("lky_provider") || "auto",
  model: sessionStorage.getItem("lky_model") || "",
  apiKey: sessionStorage.getItem("lky_api_key") || "",
  topK: Number(sessionStorage.getItem("lky_top_k") || 4),
  temperature: Number(sessionStorage.getItem("lky_temp") || 0.4),
  busy: false,
};

const CATEGORY_ICONS = {
  Geopolitics: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
  History: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 22h18"/><path d="M6 18v-7"/><path d="M10 18v-7"/><path d="M14 18v-7"/><path d="M18 18v-7"/><polygon points="12 2 20 7 4 7"/></svg>',
  Governance: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
  "Life & Discipline": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
  "Modern Tech (Extrapolation)": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>',
  "Culture & Society": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/></svg>',
};

const el = {
  sidebar: document.getElementById("sidebar"),
  sidebarBackdrop: document.getElementById("sidebarBackdrop"),
  toggleSidebarBtn: document.getElementById("toggleSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  exampleList: document.getElementById("exampleList"),
  statDocs: document.getElementById("statDocs"),
  statRecall: document.getElementById("statRecall"),
  openArchiveBtn: document.getElementById("openArchiveBtn"),
  archiveModal: document.getElementById("archiveModal"),
  closeArchiveBtn: document.getElementById("closeArchiveBtn"),
  evalDetailGrid: document.getElementById("evalDetailGrid"),
  archiveList: document.getElementById("archiveList"),
  sourceCount: document.getElementById("sourceCount"),
  providerLabel: document.getElementById("providerLabel"),
  chatStream: document.getElementById("chatStream"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendBtn: document.getElementById("sendBtn"),
  clearBtn: document.getElementById("clearBtn"),
  exportBtn: document.getElementById("exportBtn"),
  settingsBtn: document.getElementById("settingsBtn"),
  settingsModal: document.getElementById("settingsModal"),
  closeModalBtn: document.getElementById("closeModalBtn"),
  saveSettingsBtn: document.getElementById("saveSettingsBtn"),
  providerSelect: document.getElementById("providerSelect"),
  modelInput: document.getElementById("modelInput"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  topKRange: document.getElementById("topKRange"),
  topKVal: document.getElementById("topKVal"),
  tempRange: document.getElementById("tempRange"),
  tempVal: document.getElementById("tempVal"),
};

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatWithCitations(text) {
  return escapeHtml(text).replace(/\[(\d+)\]/g, '<span class="cite-pill" data-rank="$1">[$1]</span>');
}

function appendMessage(role, content, data = null) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  if (role === "user") {
    wrapper.innerHTML = `<div class="msg-role">You</div><div>${escapeHtml(content)}</div>`;
    el.chatStream.appendChild(wrapper);
    el.chatStream.scrollTop = el.chatStream.scrollHeight;
    return;
  }

  const header = document.createElement("div");
  header.className = "msg-header";
  header.innerHTML = `
    <img src="/static/lky-portrait.jpg" alt="LKY" class="msg-avatar" />
    <span class="msg-role">Lee Kuan Yew</span>
  `;
  wrapper.appendChild(header);

  const bodyEl = document.createElement("div");
  bodyEl.className = "msg-body";
  bodyEl.innerHTML = formatWithCitations(content);
  wrapper.appendChild(bodyEl);

  if (data?.warning) {
    const warnEl = document.createElement("div");
    warnEl.className = "msg-warning";
    warnEl.textContent = data.warning;
    wrapper.appendChild(warnEl);
  }

  if (data?.sources?.length) {
    const drawer = document.createElement("div");
    drawer.className = "sources-drawer";

    const listEl = document.createElement("div");
    listEl.className = "sources-list";
    listEl.innerHTML = data.sources
      .map(
        (s) => `
      <div class="source-mini-card" data-rank="${s.rank}">
        <div class="source-mini-top">
          <span>[${s.rank}] ${escapeHtml(s.title)} (${s.year})</span>
          <span>RRF ${s.rrf_score.toFixed(3)}</span>
        </div>
        <div class="source-mini-ref">${escapeHtml(s.reference)}</div>
        <div class="source-mini-excerpt">${escapeHtml(s.excerpt)}</div>
      </div>
    `
      )
      .join("");

    const summary = document.createElement("div");
    summary.className = "sources-summary";

    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "sources-toggle";
    toggleBtn.textContent = `View ${data.sources.length} Cited Sources`;
    toggleBtn.addEventListener("click", () => listEl.classList.toggle("open"));

    const metaSpan = document.createElement("span");
    metaSpan.className = "msg-meta";
    metaSpan.textContent = `${data.provider} · ${data.latency_ms} ms`;

    summary.appendChild(toggleBtn);
    summary.appendChild(metaSpan);
    drawer.appendChild(summary);
    drawer.appendChild(listEl);
    wrapper.appendChild(drawer);

    bodyEl.querySelectorAll(".cite-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        listEl.classList.add("open");
        listEl.querySelectorAll(".source-mini-card").forEach((card) => {
          card.classList.toggle("highlight", card.dataset.rank === pill.dataset.rank);
        });
      });
    });
  }

  el.chatStream.appendChild(wrapper);
  el.chatStream.scrollTop = el.chatStream.scrollHeight;
}

async function sendQuestion(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  el.sendBtn.disabled = true;

  appendMessage("user", question);
  el.messageInput.value = "";
  setSidebarOpen(false);

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: question,
        history: state.history,
        top_k: state.topK,
        provider: state.provider === "auto" ? null : state.provider,
        model: state.model || null,
        api_key: state.apiKey || null,
        temperature: state.temperature,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    appendMessage("assistant", data.answer, data);

    state.history.push({ role: "user", content: question });
    state.history.push({ role: "assistant", content: data.answer });
  } catch (err) {
    appendMessage("assistant", `Unable to reach backend (${err.message}).`);
  } finally {
    state.busy = false;
    el.sendBtn.disabled = false;
  }
}

async function init() {
  try {
    const [healthRes, examplesRes, sourcesRes, evalRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/examples"),
      fetch("/api/sources"),
      fetch("/api/eval-report"),
    ]);

    const health = await healthRes.json();
    const activeProv = state.apiKey
      ? `BYOK (${state.provider})`
      : state.provider !== "auto"
      ? state.provider
      : health.default_provider;
    el.providerLabel.textContent = `Mode: ${activeProv}`;
    el.statDocs.textContent = String(health.documents);

    const examples = (await examplesRes.json()).examples || [];
    el.exampleList.innerHTML = examples
      .map(
        (ex) => `
      <button class="example-btn" type="button">
        <span class="example-icon">${CATEGORY_ICONS[ex.category] || CATEGORY_ICONS.History}</span>
        <span>
          <span class="example-cat">${escapeHtml(ex.category)}</span>
          <span class="example-q">${escapeHtml(ex.question)}</span>
        </span>
      </button>
    `
      )
      .join("");
    el.exampleList.querySelectorAll(".example-btn").forEach((btn, idx) => {
      btn.addEventListener("click", () => sendQuestion(examples[idx].question));
    });

    const sources = (await sourcesRes.json()).sources || [];
    el.sourceCount.textContent = String(sources.length);
    el.archiveList.innerHTML = sources
      .map(
        (s) => `
      <div class="archive-item">
        <div class="archive-title">${escapeHtml(s.title)}</div>
        <div class="archive-meta">${escapeHtml(s.source_type)} · ${s.year} · ${escapeHtml(s.reference)}</div>
      </div>
    `
      )
      .join("");

    const evalData = await evalRes.json();
    if (evalData.available && evalData.report) {
      const r = evalData.report.retrieval_summary;
      const h = evalData.report.retrieval_hard_summary;
      const n = evalData.report.negative_control_summary;
      el.statRecall.textContent = `${(r.mean_recall_at_5 * 100).toFixed(0)}%`;
      el.evalDetailGrid.innerHTML = `
        <div class="eval-metric"><strong>${(r.hit_rate_at_3 * 100).toFixed(0)}%</strong><span>Overall Hit@3</span></div>
        <div class="eval-metric"><strong>${r.mrr.toFixed(3)}</strong><span>Overall MRR</span></div>
        <div class="eval-metric"><strong>${h ? (h.hit_rate_at_3 * 100).toFixed(0) + "%" : "N/A"}</strong><span>Hard Split Hit@3</span></div>
        <div class="eval-metric"><strong>${n ? (n.abstention_rate * 100).toFixed(0) + "%" : "N/A"}</strong><span>OOS Guardrail</span></div>
      `;
    }
  } catch {
    el.providerLabel.textContent = "Server Offline";
  }
}

el.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(el.messageInput.value);
});

el.messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion(el.messageInput.value);
  }
});

el.clearBtn.addEventListener("click", () => {
  state.history = [];
  el.chatStream.querySelectorAll(".msg").forEach((n) => n.remove());
});

el.exportBtn.addEventListener("click", () => {
  if (!state.history.length) return;
  const lines = ["# What Would Lee Kuan Yew Do? — Transcript\n"];
  for (const turn of state.history) {
    lines.push(`${turn.role === "user" ? "## Question" : "## Lee Kuan Yew"}\n\n${turn.content}\n`);
  }
  const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "lky-transcript.md";
  a.click();
  URL.revokeObjectURL(url);
});

function setSidebarOpen(open) {
  el.sidebar.classList.toggle("open", open);
  el.sidebarBackdrop?.classList.toggle("hidden", !open);
}

el.toggleSidebarBtn.addEventListener("click", () => setSidebarOpen(!el.sidebar.classList.contains("open")));
el.closeSidebarBtn?.addEventListener("click", () => setSidebarOpen(false));
el.sidebarBackdrop?.addEventListener("click", () => setSidebarOpen(false));
el.openArchiveBtn.addEventListener("click", () => {
  setSidebarOpen(false);
  el.archiveModal.classList.remove("hidden");
});
el.closeArchiveBtn.addEventListener("click", () => el.archiveModal.classList.add("hidden"));

el.settingsBtn.addEventListener("click", () => {
  el.providerSelect.value = state.provider;
  el.modelInput.value = state.model;
  el.apiKeyInput.value = state.apiKey;
  el.topKRange.value = state.topK;
  el.topKVal.textContent = state.topK;
  el.tempRange.value = state.temperature;
  el.tempVal.textContent = state.temperature;
  el.settingsModal.classList.remove("hidden");
});

el.closeModalBtn.addEventListener("click", () => el.settingsModal.classList.add("hidden"));
el.topKRange.addEventListener("input", () => (el.topKVal.textContent = el.topKRange.value));
el.tempRange.addEventListener("input", () => (el.tempVal.textContent = el.tempRange.value));

el.saveSettingsBtn.addEventListener("click", () => {
  state.provider = el.providerSelect.value;
  state.model = el.modelInput.value.trim();
  state.apiKey = el.apiKeyInput.value.trim();
  state.topK = Number(el.topKRange.value);
  state.temperature = Number(el.tempRange.value);

  sessionStorage.setItem("lky_provider", state.provider);
  sessionStorage.setItem("lky_model", state.model);
  sessionStorage.setItem("lky_api_key", state.apiKey);
  sessionStorage.setItem("lky_top_k", String(state.topK));
  sessionStorage.setItem("lky_temp", String(state.temperature));

  el.providerLabel.textContent = `Mode: ${state.apiKey ? "BYOK (" + state.provider + ")" : state.provider}`;
  el.settingsModal.classList.add("hidden");
});

init();

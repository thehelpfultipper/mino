const MAX_RECENT_CONVERSATIONS = 15;
const MAX_STORED_CONVERSATIONS = 50;
const INDEXING_POLL_INTERVAL_MS = 1500;
const DOCUMENT_POLL_INTERVAL_MS = 3000;
const TOAST_DURATION_MS = 4000;
const SIDEBAR_STORAGE_KEY = "mino-sidebar-open";
const ACTIVE_CONVERSATION_KEY = "mino-active-conversation";
const RESYNC_DEBOUNCE_MS = 500;
const RESYNC_RETRY_MS = 5000;
const HEALTH_POLL_INTERVAL_MS = 5000;
const FETCH_NO_CACHE = { cache: "no-store" };

let conversationId = null;
let resyncTimer = null;
let resyncInFlight = false;
let healthPollTimer = null;
let apiReachable = true;
let bootDone = false;
let conversationsExpanded = false;
let activeUploads = 0;
let indexingPollTimer = null;
let documentPollTimer = null;
let trackedIndexingFiles = new Set();
let activityCards = new Map();
let documentsCache = [];
let selectedSources = new Set();
let mentionActive = false;
let mentionQuery = "";
let mentionHighlight = 0;
let activeAbortController = null;
let isGenerating = false;
let continuationState = null;

const SEND_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z"/></svg>`;
const STOP_ICON = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="6" width="12" height="12" rx="1"/></svg>`;
const USER_AVATAR = `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="12" cy="8" r="4"/><path d="M12 14c-4.42 0-8 1.79-8 4v2h16v-2c0-2.21-3.58-4-8-4z"/></svg>`;

function createMessageAvatar(role) {
  const avatar = document.createElement("div");
  avatar.className = `message-avatar message-avatar-${role}`;
  avatar.setAttribute("aria-hidden", "true");
  if (role === "user") {
    avatar.innerHTML = USER_AVATAR;
  } else {
    const img = document.createElement("img");
    img.src = "/icons/mino.svg";
    img.alt = "";
    img.width = 28;
    img.height = 28;
    avatar.appendChild(img);
  }
  return avatar;
}
const CONTINUE_PHRASE = /^continue(\s+what you were doing)?\.?$/i;

if (typeof marked !== "undefined") {
  marked.setOptions({ breaks: true });
}

const chat = document.getElementById("chat");
const activityPanel = document.getElementById("activityPanel");
const conversationList = document.getElementById("conversationList");
const expandConversationsBtn = document.getElementById("expandConversationsBtn");
const documentList = document.getElementById("documentList");
const documentCount = document.getElementById("documentCount");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const chatForm = document.getElementById("chatForm");
const fileInput = document.getElementById("fileInput");
const uploadLabel = document.getElementById("uploadLabel");
const app = document.getElementById("app");
const sidebarToggle = document.getElementById("sidebarToggle");
const sidebarClose = document.getElementById("sidebarClose");
const sidebarOverlay = document.getElementById("sidebarOverlay");
const newChatBtn = document.getElementById("newChatBtn");
const sourceChips = document.getElementById("sourceChips");
const mentionDropdown = document.getElementById("mentionDropdown");
const toastContainer = document.getElementById("toastContainer");

function isSidebarOpen() {
  return app.classList.contains("sidebar-open");
}

function setSidebarOpen(open) {
  app.classList.toggle("sidebar-open", open);
  sidebarToggle.setAttribute("aria-expanded", String(open));
  sidebarToggle.setAttribute("aria-label", open ? "Close sidebar" : "Open sidebar");
  localStorage.setItem(SIDEBAR_STORAGE_KEY, open ? "1" : "0");
}

function showToast(message, type = "success") {
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  toastContainer.appendChild(toast);
  requestAnimationFrame(() => toast.classList.add("visible"));
  setTimeout(() => {
    toast.classList.remove("visible");
    setTimeout(() => toast.remove(), 300);
  }, TOAST_DURATION_MS);
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function documentStatusLabel(doc) {
  if (doc.status === "complete") return "Ready";
  if (doc.status === "indexing" || doc.status === "pending") {
    return doc.progress_percent > 0 ? `Indexing ${doc.progress_percent}%` : "Indexing";
  }
  if (doc.status === "failed") return "Failed";
  if (doc.status === "skipped") return "Skipped";
  return doc.status;
}

function initSidebar() {
  const stored = localStorage.getItem(SIDEBAR_STORAGE_KEY);
  const open = stored === null ? window.innerWidth > 768 : stored === "1";
  setSidebarOpen(open);

  sidebarToggle.addEventListener("click", () => setSidebarOpen(!isSidebarOpen()));
  sidebarClose.addEventListener("click", () => setSidebarOpen(false));
  sidebarOverlay.addEventListener("click", () => setSidebarOpen(false));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (mentionActive) {
        closeMentionDropdown();
        return;
      }
      if (window.innerWidth <= 768) {
        setSidebarOpen(false);
      }
    }
  });

  newChatBtn.addEventListener("click", () => createNewChat());
  expandConversationsBtn.addEventListener("click", () => {
    conversationsExpanded = true;
    loadConversations(MAX_STORED_CONVERSATIONS);
  });
}

async function loadDocuments() {
  try {
    const res = await fetch("/documents");
    if (!res.ok) return;
    const data = await res.json();
    documentsCache = data.documents || [];
    renderDocumentList(documentsCache);
    updateMentionDropdown();
    maybeStartDocumentPoll();
  } catch {
    // Non-critical
  }
}

function maybeStartDocumentPoll() {
  const hasActive = documentsCache.some(
    (d) => d.status === "pending" || d.status === "indexing"
  );
  if (hasActive && !documentPollTimer) {
    documentPollTimer = setInterval(loadDocuments, DOCUMENT_POLL_INTERVAL_MS);
  } else if (!hasActive && documentPollTimer) {
    clearInterval(documentPollTimer);
    documentPollTimer = null;
  }
}

function renderDocumentList(documents) {
  documentCount.textContent = String(documents.length);
  documentList.innerHTML = "";

  if (documents.length === 0) {
    const empty = document.createElement("p");
    empty.className = "documents-empty";
    empty.textContent = "No documents yet";
    documentList.appendChild(empty);
    return;
  }

  for (const doc of documents) {
    const row = document.createElement("div");
    row.className = "document-row";

    const info = document.createElement("div");
    info.className = "document-info";

    const name = document.createElement("span");
    name.className = "document-name";
    name.textContent = doc.filename;
    name.title = doc.filename;

    const meta = document.createElement("span");
    meta.className = "document-meta";
    const chunkLabel = doc.chunk_count === 1 ? "1 chunk" : `${doc.chunk_count || 0} chunks`;
    meta.textContent = `${chunkLabel} · ${formatFileSize(doc.size_bytes)}`;

    info.appendChild(name);
    info.appendChild(meta);

    const statusWrap = document.createElement("div");
    statusWrap.className = "document-status-wrap";

    const status = document.createElement("span");
    status.className = `document-status status-${doc.status}`;
    status.textContent = documentStatusLabel(doc);
    statusWrap.appendChild(status);

    if (doc.ocr_used) {
      const ocrBadge = document.createElement("span");
      ocrBadge.className = "document-badge ocr";
      ocrBadge.textContent = "OCR";
      statusWrap.appendChild(ocrBadge);
    }

    const actions = document.createElement("div");
    actions.className = "document-actions";

    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.className = "document-action";
    viewBtn.setAttribute("aria-label", `View ${doc.filename}`);
    viewBtn.title = "View";
    viewBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>`;
    viewBtn.addEventListener("click", () => {
      window.open(`/documents/${encodeURIComponent(doc.filename)}`, "_blank");
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "document-action delete";
    deleteBtn.setAttribute("aria-label", `Delete ${doc.filename}`);
    deleteBtn.title = "Delete";
    deleteBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M19 6v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6M8 6V4a2 2 0 012-2h4a2 2 0 012 2v2"/></svg>`;
    deleteBtn.addEventListener("click", () => deleteDocument(doc.filename));

    actions.appendChild(viewBtn);
    actions.appendChild(deleteBtn);

    row.appendChild(info);
    row.appendChild(statusWrap);
    row.appendChild(actions);
    documentList.appendChild(row);
  }
}

async function deleteDocument(filename) {
  if (!confirm(`Delete "${filename}"? This removes the file and all indexed content.`)) {
    return;
  }

  try {
    const res = await fetch(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "Could not delete document.", "error");
      return;
    }
    selectedSources.delete(filename);
    renderSourceChips();
    await loadDocuments();
    showToast(`${filename} deleted`);
  } catch {
    showToast("Could not delete document.", "error");
  }
}

function getMentionableDocuments() {
  return documentsCache.filter(
    (d) => d.status === "complete" && !selectedSources.has(d.filename)
  );
}

function getMentionMatches() {
  const available = getMentionableDocuments();
  if (!mentionQuery) return available;
  const q = mentionQuery.toLowerCase();
  return available.filter((d) => d.filename.toLowerCase().includes(q));
}

function closeMentionDropdown() {
  mentionActive = false;
  mentionQuery = "";
  mentionHighlight = 0;
  mentionDropdown.hidden = true;
  mentionDropdown.innerHTML = "";
  questionInput.setAttribute("aria-expanded", "false");
}

function updateMentionDropdown() {
  if (!mentionActive) return;

  const matches = getMentionMatches();
  mentionDropdown.innerHTML = "";

  if (matches.length === 0) {
    const empty = document.createElement("div");
    empty.className = "mention-empty";
    empty.textContent = mentionQuery ? "No matching documents" : "No documents ready";
    mentionDropdown.appendChild(empty);
    mentionDropdown.hidden = false;
    questionInput.setAttribute("aria-expanded", "true");
    return;
  }

  matches.forEach((doc, index) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "mention-item" + (index === mentionHighlight ? " highlighted" : "");
    item.setAttribute("role", "option");
    item.textContent = doc.filename;
    item.addEventListener("mousedown", (e) => {
      e.preventDefault();
      selectMentionDocument(doc.filename);
    });
    mentionDropdown.appendChild(item);
  });

  mentionDropdown.hidden = false;
  questionInput.setAttribute("aria-expanded", "true");
}

function selectMentionDocument(filename) {
  selectedSources.add(filename);
  renderSourceChips();

  const value = questionInput.value;
  const atIndex = value.lastIndexOf("@");
  if (atIndex >= 0) {
    questionInput.value = value.slice(0, atIndex).trimEnd();
  }

  closeMentionDropdown();
  questionInput.focus();
}

function handleMentionInput() {
  const value = questionInput.value;
  const cursor = questionInput.selectionStart ?? value.length;
  const beforeCursor = value.slice(0, cursor);
  const atIndex = beforeCursor.lastIndexOf("@");

  if (atIndex < 0) {
    closeMentionDropdown();
    return;
  }

  const afterAt = beforeCursor.slice(atIndex + 1);
  if (/\s/.test(afterAt)) {
    closeMentionDropdown();
    return;
  }

  mentionActive = true;
  mentionQuery = afterAt;
  mentionHighlight = 0;
  updateMentionDropdown();
}

function renderSourceChips({ persist = true } = {}) {
  sourceChips.innerHTML = "";
  if (selectedSources.size === 0) {
    sourceChips.hidden = true;
    if (persist) persistConversationSources();
    return;
  }

  sourceChips.hidden = false;
  for (const filename of selectedSources) {
    const chip = document.createElement("span");
    chip.className = "source-chip";

    const label = document.createElement("span");
    label.textContent = filename;

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "source-chip-remove";
    removeBtn.setAttribute("aria-label", `Remove ${filename}`);
    removeBtn.textContent = "×";
    removeBtn.addEventListener("click", () => {
      selectedSources.delete(filename);
      renderSourceChips();
      updateMentionDropdown();
    });

    chip.appendChild(label);
    chip.appendChild(removeBtn);
    sourceChips.appendChild(chip);
  }
  if (persist) persistConversationSources();
}

async function createNewChat() {
  abortActiveStream();
  continuationState = null;
  setGenerating(false);
  hideTypingIndicator();
  const res = await fetchConversations("/conversations", { method: "POST" });
  const data = await res.json();
  setActiveConversation(data.conversation_id);
  clearChat();
  applyConversationSources([]);
  await persistConversationSources();
  await loadConversations(conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS);
  if (window.innerWidth <= 768) setSidebarOpen(false);
  questionInput.focus();
}

function setActiveConversation(id) {
  if (!id) return;
  conversationId = id;
  localStorage.setItem(ACTIVE_CONVERSATION_KEY, id);
}

function clearActiveConversationStorage() {
  localStorage.removeItem(ACTIVE_CONVERSATION_KEY);
}

function fetchConversations(url, options = {}) {
  return fetch(url, { ...FETCH_NO_CACHE, ...options });
}

async function persistConversationSources() {
  if (!conversationId) return;
  try {
    await fetchConversations(`/conversations/${encodeURIComponent(conversationId)}/sources`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sources: Array.from(selectedSources) }),
    });
  } catch {
    // Non-critical; sources restore on next successful save
  }
}

function applyConversationSources(sources) {
  selectedSources = new Set(Array.isArray(sources) ? sources : []);
  renderSourceChips({ persist: false });
}

async function loadConversation(id) {
  if (!id) return false;
  let res;
  try {
    res = await fetchConversations(`/conversations/${encodeURIComponent(id)}`);
  } catch {
    return null;
  }
  if (!res.ok) return false;

  continuationState = null;
  const data = await res.json();
  setActiveConversation(id);
  clearChat();
  for (const msg of data.messages) {
    addMessage(msg.role, msg.content);
  }
  applyConversationSources(data.sources);
  return true;
}

async function restoreSession() {
  const storedId = localStorage.getItem(ACTIVE_CONVERSATION_KEY);
  if (storedId) {
    const loaded = await loadConversation(storedId);
    if (loaded === true) {
      await loadConversations(conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS);
      return;
    }
    if (loaded === null) throw new Error("api unavailable");
    clearActiveConversationStorage();
  }

  let listRes;
  try {
    listRes = await fetchConversations(`/conversations?limit=${MAX_RECENT_CONVERSATIONS}`);
  } catch {
    throw new Error("api unavailable");
  }
  if (!listRes.ok) throw new Error("api unavailable");

  const listData = await listRes.json();
  const conversations = listData.conversations || [];

  if (storedId && !conversations.some((c) => c.conversation_id === storedId)) {
    clearActiveConversationStorage();
  }

  if (conversations.length > 0) {
    const loaded = await loadConversation(conversations[0].conversation_id);
    if (loaded === true) {
      await loadConversations(conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS);
      return;
    }
    if (loaded === null) throw new Error("api unavailable");
  }

  await createNewChat();
}

function scheduleResyncSession() {
  if (isGenerating || activeAbortController) return;
  if (resyncTimer) clearTimeout(resyncTimer);
  resyncTimer = setTimeout(() => {
    resyncTimer = null;
    resyncSession();
  }, RESYNC_DEBOUNCE_MS);
}

async function resyncSession() {
  if (isGenerating || activeAbortController || resyncInFlight) return;
  resyncInFlight = true;
  let shouldRetry = false;
  try {
    await restoreSession();
    await loadDocuments();
    await resumeActiveIndexing();
    apiReachable = true;
  } catch {
    shouldRetry = document.visibilityState === "visible";
    apiReachable = false;
  } finally {
    resyncInFlight = false;
  }
  if (shouldRetry && !resyncTimer) {
    resyncTimer = setTimeout(() => {
      resyncTimer = null;
      resyncSession();
    }, RESYNC_RETRY_MS);
  }
}

async function probeApiHealth() {
  try {
    const res = await fetch("/health", FETCH_NO_CACHE);
    const reachable = res.ok;
    if (bootDone && !apiReachable && reachable) scheduleResyncSession();
    apiReachable = reachable;
  } catch {
    apiReachable = false;
  }
}

function ensureHealthPoll() {
  if (healthPollTimer) return;
  healthPollTimer = setInterval(() => {
    if (document.visibilityState === "visible") probeApiHealth();
  }, HEALTH_POLL_INTERVAL_MS);
}

async function loadConversations(limit = MAX_RECENT_CONVERSATIONS) {
  const res = await fetchConversations(`/conversations?limit=${limit}`);
  if (!res.ok) throw new Error("conversations unavailable");
  const data = await res.json();
  renderConversationList(data.conversations);
  expandConversationsBtn.hidden = conversationsExpanded || data.total <= MAX_RECENT_CONVERSATIONS;
  return data.conversations;
}

function renderConversationList(conversations) {
  conversationList.innerHTML = "";
  for (const conv of conversations || []) {
    if (!conv.conversation_id) continue;
    const row = document.createElement("div");
    row.className = "conversation-row" + (conv.conversation_id === conversationId ? " active" : "");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "conversation-item";
    btn.textContent = conv.title;
    btn.title = conv.title;
    btn.addEventListener("click", () => switchConversation(conv.conversation_id));

    const deleteBtn = document.createElement("button");
    deleteBtn.type = "button";
    deleteBtn.className = "conversation-delete";
    deleteBtn.setAttribute("aria-label", `Delete ${conv.title}`);
    deleteBtn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg>`;
    deleteBtn.addEventListener("click", (e) => deleteConversation(conv.conversation_id, e));

    row.appendChild(btn);
    row.appendChild(deleteBtn);
    conversationList.appendChild(row);
  }
}

async function deleteConversation(id, event) {
  event.stopPropagation();
  let res;
  if (!id) {
    res = await fetchConversations("/conversations/", { method: "DELETE" });
  } else {
    res = await fetchConversations(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
  }
  if (!res.ok) {
    showToast("Could not delete conversation. Try again.", "error");
    return;
  }

  const wasActive = id === conversationId;
  let conversations;
  try {
    conversations = await loadConversations(
      conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS
    );
  } catch {
    showToast("Deleted, but could not refresh the list.", "error");
    return;
  }

  if (!wasActive) return;

  if (conversations.length > 0) {
    await switchConversation(conversations[0].conversation_id);
  } else {
    await createNewChat();
  }
}

async function switchConversation(id) {
  if (id === conversationId) return;
  abortActiveStream();
  continuationState = null;
  setGenerating(false);
  hideTypingIndicator();
  if (!(await loadConversation(id))) return;
  await loadConversations(conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS);
  if (window.innerWidth <= 768) setSidebarOpen(false);
}

function clearChat() {
  chat.innerHTML = "";
}

function scrollChat() {
  chat.scrollTop = chat.scrollHeight;
}

function formatSourcesUsed(sourcesUsed, chunksRetrieved = null) {
  if (!sourcesUsed || sourcesUsed.length === 0) return null;
  const parts = sourcesUsed.map((s) => {
    const doc = documentsCache.find((d) => d.filename === s.filename);
    const indexed = doc?.chunk_count;
    if (chunksRetrieved != null && sourcesUsed.length === 1) {
      const indexedLabel = indexed != null ? ` of ${indexed} indexed` : "";
      return `${s.filename} (retrieved ${chunksRetrieved}${indexedLabel})`;
    }
    const chunkLabel = s.chunks === 1 ? "1 chunk" : `${s.chunks} chunks`;
    return `${s.filename} (${chunkLabel})`;
  });
  const prefix = chunksRetrieved != null && sourcesUsed.length > 1
    ? `Retrieved ${chunksRetrieved} chunks from `
    : "Sources: ";
  return prefix + parts.join(", ");
}

function renderMessageContent(el, text, role, { streaming = false } = {}) {
  const content = text || "";
  if (role === "assistant" && typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    el.classList.toggle("is-streaming", streaming);
    if (el.dataset.renderedText === content) return;
    el.dataset.renderedText = content;
    el.innerHTML = DOMPurify.sanitize(marked.parse(content));
    el.querySelectorAll("a[href]").forEach((a) => {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener");
    });
    return;
  }
  el.classList.remove("is-streaming");
  delete el.dataset.renderedText;
  el.textContent = content;
}

function attachSourcesFooter(body, sourcesUsed, chunksRetrieved) {
  const existing = body.querySelector(".message-sources");
  if (existing) existing.remove();
  const text = formatSourcesUsed(sourcesUsed, chunksRetrieved);
  if (!text) return;
  const sources = document.createElement("div");
  sources.className = "message-sources";
  sources.textContent = text;
  body.appendChild(sources);
}

function removeStoppedIndicator(body) {
  const el = body.querySelector(".message-stopped");
  if (el) el.remove();
}

function showStoppedIndicator(body) {
  removeStoppedIndicator(body);
  const el = document.createElement("div");
  el.className = "message-stopped";
  el.textContent = "(stopped)";
  body.appendChild(el);
}

function createAssistantBubble() {
  const row = document.createElement("div");
  row.className = "message-row assistant";

  const avatar = createMessageAvatar("assistant");

  const body = document.createElement("div");
  body.className = "message-body";

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "Mino";

  const bubble = document.createElement("div");
  bubble.className = "message";

  body.appendChild(label);
  body.appendChild(bubble);
  row.appendChild(avatar);
  row.appendChild(body);
  chat.appendChild(row);
  scrollChat();
  return { row, body, bubble };
}

function addMessage(role, content, sourcesUsed = null, chunksRetrieved = null) {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;

  const avatar = createMessageAvatar(role);

  const body = document.createElement("div");
  body.className = "message-body";

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "Mino";

  const bubble = document.createElement("div");
  bubble.className = "message";
  renderMessageContent(bubble, content, role);

  body.appendChild(label);
  body.appendChild(bubble);

  if (role === "assistant" && sourcesUsed && sourcesUsed.length > 0) {
    attachSourcesFooter(body, sourcesUsed, chunksRetrieved);
  }

  row.appendChild(avatar);
  row.appendChild(body);
  chat.appendChild(row);
  scrollChat();
  return { row, body, bubble };
}

let typingRow = null;

function showTypingIndicator() {
  hideTypingIndicator();
  typingRow = document.createElement("div");
  typingRow.className = "message-row assistant";
  typingRow.id = "typingIndicator";

  const avatar = createMessageAvatar("assistant");

  const body = document.createElement("div");
  body.className = "message-body";

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = "Mino";

  const indicator = document.createElement("div");
  indicator.className = "typing-indicator";
  indicator.innerHTML = "<span></span><span></span><span></span>";

  body.appendChild(label);
  body.appendChild(indicator);
  typingRow.appendChild(avatar);
  typingRow.appendChild(body);
  chat.appendChild(typingRow);
  scrollChat();
}

function setTypingStatus(phase) {
  if (!typingRow) return;
  const label = typingRow.querySelector(".message-label");
  if (!label) return;
  if (phase === "searching") {
    label.textContent = "Mino · Searching documents…";
  } else if (phase === "generating") {
    label.textContent = "Mino · Thinking…";
  } else {
    label.textContent = "Mino";
  }
}

function hideTypingIndicator() {
  if (typingRow) {
    typingRow.remove();
    typingRow = null;
  }
}

function setGenerating(generating) {
  isGenerating = generating;
  questionInput.disabled = generating;
  sendBtn.type = generating ? "button" : "submit";
  sendBtn.classList.toggle("is-stop", generating);
  sendBtn.setAttribute("aria-label", generating ? "Stop response" : "Send message");
  sendBtn.innerHTML = generating ? STOP_ICON : SEND_ICON;
}

function abortActiveStream() {
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
}

async function readSSEStream(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) {
          try {
            onEvent(JSON.parse(line.slice(6)));
          } catch {
            // ignore malformed frames
          }
        }
      }
    }
  }
}

async function streamAsk({
  question,
  sources,
  partialAnswer = "",
  existingBubble = null,
  existingBody = null,
  existingRow = null,
}) {
  const abortController = new AbortController();
  activeAbortController = abortController;

  const params = new URLSearchParams({ question, conversation_id: conversationId });
  if (sources.length > 0) params.set("sources", sources.join(","));
  if (partialAnswer) params.set("partial_answer", partialAnswer);

  let accumulated = partialAnswer || "";
  let bubble = null;
  let body = existingBody;
  let row = existingRow;
  let streamError = null;
  let streamCompleted = false;
  let streamRafId = null;
  let pendingStreamText = null;

  function flushStreamRender() {
    streamRafId = null;
    if (bubble && pendingStreamText != null) {
      renderMessageContent(bubble, pendingStreamText, "assistant", { streaming: true });
      scrollChat();
    }
  }

  function scheduleStreamRender(text) {
    pendingStreamText = text;
    if (streamRafId == null) {
      streamRafId = requestAnimationFrame(flushStreamRender);
    }
  }

  function cancelStreamRender() {
    if (streamRafId != null) {
      cancelAnimationFrame(streamRafId);
      streamRafId = null;
    }
    pendingStreamText = null;
  }

  try {
    const res = await fetch(`/ask/stream?${params}`, {
      method: "POST",
      signal: abortController.signal,
    });

    if (!res.ok) {
      hideTypingIndicator();
      let detail = "Something went wrong. Please try again.";
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch {
        // ignore parse errors
      }
      const errBubble = existingBubble;
      if (!errBubble) addMessage("assistant", detail);
      else renderMessageContent(errBubble, detail, "assistant");
      showToast(detail, "error");
      return { ok: false, aborted: false };
    }

    await readSSEStream(res, (event) => {
      if (event.type === "status") {
        setTypingStatus(event.phase);
      } else if (event.type === "token") {
        if (!bubble) {
          hideTypingIndicator();
          if (existingBubble) {
            bubble = existingBubble;
            body = existingBody;
            row = existingRow;
          } else {
            const created = createAssistantBubble();
            row = created.row;
            body = created.body;
            bubble = created.bubble;
          }
        }
        removeStoppedIndicator(body);
        accumulated += event.content;
        scheduleStreamRender(accumulated);
      } else if (event.type === "done") {
        streamCompleted = true;
        cancelStreamRender();
        if (body && bubble) {
          removeStoppedIndicator(body);
          renderMessageContent(bubble, accumulated, "assistant", { streaming: false });
          attachSourcesFooter(body, event.sources_used, event.chunks_retrieved);
          scrollChat();
        }
        continuationState = null;
      } else if (event.type === "error") {
        streamError = event.detail || "Something went wrong.";
      }
    });

    if (!streamCompleted && !streamError && !abortController.signal.aborted) {
      streamError = "The response ended unexpectedly. Please try again.";
    }

    if (streamError) {
      cancelStreamRender();
      hideTypingIndicator();
      if (!bubble) addMessage("assistant", streamError);
      else renderMessageContent(bubble, streamError, "assistant");
      showToast(streamError, "error");
      return { ok: false, aborted: false };
    }

    if (abortController.signal.aborted) {
      cancelStreamRender();
      if (bubble && accumulated) {
        renderMessageContent(bubble, accumulated, "assistant", { streaming: true });
      }
      return {
        ok: false,
        aborted: true,
        accumulated,
        row: row || existingRow,
        body: body || existingBody,
        bubble: bubble || existingBubble,
        question,
        sources,
      };
    }

    await loadConversations(conversationsExpanded ? MAX_STORED_CONVERSATIONS : MAX_RECENT_CONVERSATIONS);
    return { ok: true, aborted: false };
  } catch (err) {
    cancelStreamRender();
    hideTypingIndicator();
    if (err.name === "AbortError") {
      cancelStreamRender();
      if (bubble && accumulated) {
        renderMessageContent(bubble, accumulated, "assistant", { streaming: true });
      }
      return {
        ok: false,
        aborted: true,
        accumulated,
        row: row || existingRow,
        body: body || existingBody,
        bubble: bubble || existingBubble,
        question,
        sources,
      };
    }
    if (!bubble) {
      addMessage("assistant", "Could not reach Mino. Check that the server and Ollama are running.");
    } else if (accumulated) {
      showToast("Connection lost before the response finished.", "error");
    } else {
      showToast("Could not reach Mino.", "error");
    }
    return { ok: false, aborted: false };
  } finally {
    activeAbortController = null;
  }
}

questionInput.addEventListener("input", handleMentionInput);

questionInput.addEventListener("keydown", (e) => {
  if (!mentionActive || mentionDropdown.hidden) return;

  const matches = getMentionMatches();

  if (e.key === "ArrowDown") {
    e.preventDefault();
    mentionHighlight = Math.min(mentionHighlight + 1, Math.max(matches.length - 1, 0));
    updateMentionDropdown();
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    mentionHighlight = Math.max(mentionHighlight - 1, 0);
    updateMentionDropdown();
  } else if (e.key === "Enter" && matches.length > 0) {
    e.preventDefault();
    selectMentionDocument(matches[mentionHighlight].filename);
  } else if (e.key === "Escape") {
    e.preventDefault();
    closeMentionDropdown();
  }
});

sendBtn.addEventListener("click", (e) => {
  if (isGenerating) {
    e.preventDefault();
    abortActiveStream();
  }
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const rawQuestion = questionInput.value.trim();
  if (!rawQuestion || isGenerating) return;
  if (!conversationId) return;

  closeMentionDropdown();

  const isContinue = CONTINUE_PHRASE.test(rawQuestion) && continuationState;
  let question;
  let sources;
  let partialAnswer = "";
  let existingBubble = null;
  let existingBody = null;
  let existingRow = null;

  if (isContinue) {
    ({ question, partialAnswer, sources, assistantRow: existingRow } = continuationState);
    existingBody = existingRow.querySelector(".message-body");
    existingBubble = existingRow.querySelector(".message");
    removeStoppedIndicator(existingBody);
    continuationState = null;
    questionInput.value = "";
  } else {
    question = rawQuestion;
    sources = Array.from(selectedSources);
    addMessage("user", question);
    questionInput.value = "";
    continuationState = null;
  }

  setGenerating(true);
  showTypingIndicator();

  const result = await streamAsk({
    question,
    sources,
    partialAnswer,
    existingBubble,
    existingBody,
    existingRow,
  });

  if (result.aborted) {
    hideTypingIndicator();
    if (result.bubble && result.accumulated) {
      renderMessageContent(result.bubble, result.accumulated, "assistant", { streaming: true });
      showStoppedIndicator(result.body);
      continuationState = {
        question: result.question,
        partialAnswer: result.accumulated,
        sources: result.sources,
        assistantRow: result.row,
      };
    }
  }

  setGenerating(false);
  questionInput.focus();
});

function createActivityCard(id, filename) {
  const card = document.createElement("div");
  card.className = "activity-card";
  card.dataset.id = id;
  card.innerHTML = `
    <div class="activity-card-header">
      <div class="activity-card-title">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><path d="M14 2v6h6"/></svg>
        <span class="filename"></span>
      </div>
      <span class="activity-card-status"></span>
    </div>
    <div class="progress-track"><div class="progress-fill"></div></div>
    <div class="progress-label">
      <span class="progress-detail"></span>
      <span class="progress-percent"></span>
    </div>
    <div class="activity-card-detail slow-detail" hidden></div>
  `;
  card.querySelector(".filename").textContent = filename;
  activityPanel.appendChild(card);
  activityCards.set(id, card);
  return card;
}

function updateActivityCard(id, updates) {
  const card = activityCards.get(id);
  if (!card) return;

  const statusEl = card.querySelector(".activity-card-status");
  const fill = card.querySelector(".progress-fill");
  const detail = card.querySelector(".progress-detail");
  const percent = card.querySelector(".progress-percent");
  const slowDetail = card.querySelector(".slow-detail");

  if (updates.statusText !== undefined) statusEl.textContent = updates.statusText;
  if (updates.statusClass !== undefined) {
    statusEl.className = "activity-card-status " + (updates.statusClass || "");
  }
  if (updates.cardClass !== undefined) {
    card.className = "activity-card " + (updates.cardClass || "");
  }
  if (updates.progress !== undefined) {
    if (updates.indeterminate) {
      fill.classList.add("indeterminate");
      fill.style.width = "";
    } else {
      fill.classList.remove("indeterminate");
      fill.style.width = updates.progress + "%";
    }
  }
  if (updates.detail !== undefined) detail.textContent = updates.detail;
  if (updates.percent !== undefined) percent.textContent = updates.percent;
  if (updates.slowDetail !== undefined) {
    if (updates.slowDetail) {
      slowDetail.textContent = updates.slowDetail;
      slowDetail.hidden = false;
      slowDetail.classList.add("slow-warning");
    } else {
      slowDetail.hidden = true;
      slowDetail.textContent = "";
    }
  }
}

function removeActivityCard(id, delay = 0) {
  const card = activityCards.get(id);
  if (!card) return;
  const remove = () => {
    card.remove();
    activityCards.delete(id);
  };
  if (delay > 0) {
    setTimeout(remove, delay);
  } else {
    remove();
  }
}

function setUploadDisabled(disabled) {
  uploadLabel.classList.toggle("disabled", disabled);
  fileInput.disabled = disabled;
}

function uploadWithProgress(file) {
  return new Promise((resolve, reject) => {
    const cardId = `upload-${file.name}-${Date.now()}`;
    createActivityCard(cardId, file.name);
    updateActivityCard(cardId, {
      statusText: "Uploading",
      detail: "Sending to Mino…",
      percent: "",
      indeterminate: true,
      progress: 0,
    });

    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append("files", file);

    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        updateActivityCard(cardId, {
          indeterminate: false,
          progress: pct,
          percent: pct + "%",
          detail: "Uploading…",
        });
      }
    });

    xhr.addEventListener("load", () => {
      let data;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        reject(new Error("Invalid response"));
        return;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        updateActivityCard(cardId, {
          statusText: "Uploaded",
          statusClass: "success",
          progress: 100,
          percent: "100%",
          detail: "Starting indexing…",
        });
        resolve({ cardId, filename: file.name, data });
      } else {
        const detail = data.detail || "Upload failed.";
        updateActivityCard(cardId, {
          statusText: "Failed",
          statusClass: "warning",
          cardClass: "failed",
          detail,
        });
        removeActivityCard(cardId, 5000);
        showToast(detail, "error");
        reject(new Error(detail));
      }
    });

    xhr.addEventListener("error", () => {
      updateActivityCard(cardId, {
        statusText: "Failed",
        statusClass: "warning",
        cardClass: "failed",
        detail: "Network error during upload.",
      });
      removeActivityCard(cardId, 5000);
      showToast("Network error during upload.", "error");
      reject(new Error("Network error"));
    });

    xhr.open("POST", "/upload");
    xhr.send(formData);
  });
}

function formatEta(etaSec) {
  if (!etaSec || etaSec <= 0) return null;
  const minutes = Math.max(1, Math.round(etaSec / 60));
  if (minutes > 10) return "About 10+ min remaining";
  return `About ${minutes} min remaining`;
}

function renderIndexingState(cardId, job) {
  const terminal = ["complete", "failed", "skipped", "unknown"].includes(job.status);

  if (job.status === "complete") {
    updateActivityCard(cardId, {
      statusText: "Ready",
      statusClass: "success",
      cardClass: "complete",
      indeterminate: false,
      progress: 100,
      percent: "100%",
      detail: "Ready to query",
      slowDetail: "",
    });
    removeActivityCard(cardId, 3000);
    trackedIndexingFiles.delete(job.filename);
    const toastMsg = job.ocr_used
      ? `${job.filename} is ready (indexed with OCR)`
      : `${job.filename} is ready`;
    showToast(toastMsg);
    loadDocuments();
    return true;
  }

  if (job.status === "failed") {
    const detail = job.error || "Indexing failed.";
    updateActivityCard(cardId, {
      statusText: "Failed",
      statusClass: "warning",
      cardClass: "failed",
      detail,
      slowDetail: "",
    });
    removeActivityCard(cardId, 8000);
    trackedIndexingFiles.delete(job.filename);
    showToast(`${job.filename}: ${detail}`, "error");
    loadDocuments();
    return true;
  }

  if (job.status === "skipped") {
    const detail = job.error || "No extractable text in PDF.";
    updateActivityCard(cardId, {
      statusText: "Skipped",
      statusClass: "warning",
      cardClass: "skipped",
      detail,
      slowDetail: "",
    });
    removeActivityCard(cardId, 8000);
    trackedIndexingFiles.delete(job.filename);
    showToast(`${job.filename}: ${detail}`, "error");
    loadDocuments();
    return true;
  }

  let slowDetail = "";
  if (job.slow_warning) {
    const eta = formatEta(job.eta_sec);
    if (eta) {
      slowDetail = `This is taking longer than expected. ${eta}`;
    } else if (job.progress_percent === 0) {
      slowDetail = "This is taking longer than expected. Large PDFs can take several minutes on local hardware.";
    } else {
      slowDetail = "This is taking longer than expected.";
    }
  }

  updateActivityCard(cardId, {
    statusText: "Indexing",
    statusClass: "",
    detail: "Embedding chunks on local hardware…",
    indeterminate: job.status === "pending" || job.total_chunks === 0,
    progress: job.progress_percent,
    percent: job.total_chunks > 0 ? job.progress_percent + "%" : "",
    slowDetail,
  });

  return terminal;
}

async function pollIndexing() {
  if (trackedIndexingFiles.size === 0) {
    if (indexingPollTimer) {
      clearInterval(indexingPollTimer);
      indexingPollTimer = null;
    }
    return;
  }

  const filenames = Array.from(trackedIndexingFiles).join(",");
  try {
    const res = await fetch(`/indexing/status?filenames=${encodeURIComponent(filenames)}`);
    const data = await res.json();

    for (const job of data.jobs) {
      const cardId = `index-${job.filename}`;
      if (!activityCards.has(cardId)) {
        createActivityCard(cardId, job.filename);
      }
      renderIndexingState(cardId, job);
    }
  } catch {
    // Keep polling on transient errors
  }

  if (trackedIndexingFiles.size === 0 && indexingPollTimer) {
    clearInterval(indexingPollTimer);
    indexingPollTimer = null;
  }
}

function startIndexingPoll(filenames) {
  for (const filename of filenames) {
    trackedIndexingFiles.add(filename);
    const cardId = `index-${filename}`;
    if (!activityCards.has(cardId)) {
      createActivityCard(cardId, filename);
      updateActivityCard(cardId, {
        statusText: "Indexing",
        detail: "Waiting for Librarian…",
        indeterminate: true,
        progress: 0,
        percent: "",
      });
    }
  }
  if (!indexingPollTimer) {
    pollIndexing();
    indexingPollTimer = setInterval(pollIndexing, INDEXING_POLL_INTERVAL_MS);
  }
  loadDocuments();
}

async function resumeActiveIndexing() {
  try {
    const res = await fetch("/indexing/active");
    const data = await res.json();
    if (data.jobs && data.jobs.length > 0) {
      startIndexingPoll(data.jobs.map((j) => j.filename));
    }
  } catch {
    // Non-critical on load
  }
}

fileInput.addEventListener("change", async (e) => {
  const files = Array.from(e.target.files);
  if (!files.length) return;

  activeUploads += files.length;
  setUploadDisabled(true);

  const uploadedFilenames = [];

  for (const file of files) {
    try {
      const result = await uploadWithProgress(file);
      uploadedFilenames.push(result.filename);
      const uploadCardId = result.cardId;
      setTimeout(() => {
        if (activityCards.has(uploadCardId)) {
          removeActivityCard(uploadCardId);
        }
      }, 1500);
    } catch {
      // Error already shown on card and toast
    }
  }

  if (uploadedFilenames.length > 0) {
    startIndexingPoll(uploadedFilenames);
  }

  activeUploads -= files.length;
  if (activeUploads <= 0) {
    activeUploads = 0;
    setUploadDisabled(false);
  }

  e.target.value = "";
});

async function boot() {
  initSidebar();
  try {
    await restoreSession();
  } catch {
    // API may still be starting; health poll and resync will recover
  }
  await loadDocuments();
  await resumeActiveIndexing();
  questionInput.focus();
  bootDone = true;
  ensureHealthPoll();
  probeApiHealth();
}

boot();

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") scheduleResyncSession();
});

window.addEventListener("pageshow", (event) => {
  if (event.persisted) scheduleResyncSession();
});

window.addEventListener("online", () => scheduleResyncSession());

window.addEventListener("focus", () => {
  if (bootDone) scheduleResyncSession();
});

window.addEventListener("storage", (event) => {
  if (event.key !== ACTIVE_CONVERSATION_KEY || !event.newValue) return;
  if (event.newValue === conversationId) return;
  scheduleResyncSession();
});

window.addEventListener("beforeunload", () => {
  if (resyncTimer) clearTimeout(resyncTimer);
  if (healthPollTimer) clearInterval(healthPollTimer);
  if (indexingPollTimer) clearInterval(indexingPollTimer);
  if (documentPollTimer) clearInterval(documentPollTimer);
});

document.addEventListener("click", (e) => {
  if (!mentionDropdown.contains(e.target) && e.target !== questionInput) {
    closeMentionDropdown();
  }
});

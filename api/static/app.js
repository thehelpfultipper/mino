let conversationId = null;

async function initConversation() {
  const res = await fetch("/conversations", { method: "POST" });
  const data = await res.json();
  conversationId = data.conversation_id;
}

function addMessage(role, content) {
  const chat = document.getElementById("chat");
  const bubble = document.createElement("div");
  bubble.className = `message ${role}`;
  bubble.textContent = content;
  chat.appendChild(bubble);
  chat.scrollTop = chat.scrollHeight;
}

document.getElementById("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("questionInput");
  const question = input.value.trim();
  if (!question) return;

  addMessage("user", question);
  input.value = "";

  const params = new URLSearchParams({ question, conversation_id: conversationId });
  const res = await fetch(`/ask?${params}`, { method: "POST" });
  const data = await res.json();

  addMessage("assistant", data.answer);
});

document.getElementById("fileInput").addEventListener("change", async (e) => {
  const files = Array.from(e.target.files);
  if (!files.length) return;

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  const label = files.length === 1 ? files[0].name : `${files.length} PDFs`;
  addMessage("assistant", `Uploading ${label}...`);

  const res = await fetch("/upload", { method: "POST", body: formData });
  const data = await res.json();

  if (!res.ok) {
    addMessage("assistant", data.detail || "Upload failed.");
    e.target.value = "";
    return;
  }

  const names = data.filenames.join(", ");
  addMessage("assistant", `${names} uploaded — ${data.status}`);
  e.target.value = "";
});

initConversation();
# api/src/main.py

import os
import json
import re
import shutil
import time
import uuid
import asyncio
import numpy as np
import httpx
import requests
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from redis import Redis
from redis.commands.search.query import Query

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
REDIS_HOST = os.environ.get("REDIS_HOST", "vector-db")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gemma4")
INDEX_NAME = "mino_docs_v2"
DOC_PREFIX = "doc:"
UPLOAD_FOLDER = "/app/documents"
HISTORY_PREFIX = "history:"
CONVERSATIONS_ZSET = "conversations:zset"
CONVERSATION_META_PREFIX = "conversation:"
INDEXING_PREFIX = "indexing:"
MAX_HISTORY_MESSAGES = 20
MAX_RECENT_CONVERSATIONS = 15
MAX_STORED_CONVERSATIONS = 50
INDEXING_SLOW_THRESHOLD_SEC = 180
RETRIEVAL_K_DEFAULT = 8
RETRIEVAL_K_SCOPED = 12
QUERY_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "whats", "how", "when", "where", "who", "why", "which",
    "do", "does", "did", "can", "could", "would", "should", "will",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that",
    "in", "on", "at", "to", "for", "of", "and", "or", "but", "not", "no",
    "tell", "give", "show", "find", "get", "about", "from", "with",
})
SUMMARY_QUERY_TERMS = frozenset({
    "summary", "summarize", "summarise", "breakdown", "overview", "outline",
    "highlights", "highlight",
})
SUMMARY_QUERY_PHRASES = (
    "quick summary",
    "key points",
    "key point",
    "break down this",
    "break down the",
    "break down my",
)
VAGUE_FOLLOWUP_PHRASES = (
    "what does this mean",
    "what does that mean",
    "what does this all mean",
    "what does it mean",
    "what does all this mean",
    "explain this",
    "explain that",
    "in plain english",
    "plain english",
    "make sense of",
    "help me understand",
    "what do these mean",
    "what do those mean",
    "so what does this mean",
    "what's the takeaway",
    "whats the takeaway",
)
DOC_SUMMARY_MARKER = "[key fields — document summary]"
PAGE_KEY_FIELDS_MARKER = "[key fields — page"
NARRATIVE_SNIPPET_MAX_CHARS = 450
EXPLANATION_MAX_FACT_LINES = 10
EXPLANATION_TEMPERATURE = 0.25
EXPLANATION_REPEAT_PENALTY = 1.12
OUTCOME_FIELD_PATTERN = re.compile(
    r"\b(total|tax|payment|refund|income|agi|withhold|owed|benefit|wage|due|balance)\b",
    re.IGNORECASE,
)
SUMMARY_EMPTY_CONTEXT = (
    "No extractable content found in the selected documents. "
    "If documents were recently uploaded, wait for indexing to complete."
)
TERMINAL_INDEXING_STATUSES = {"complete", "failed", "skipped"}
ACTIVE_INDEXING_STATUSES = {"pending", "indexing"}

redis_client = Redis(host=REDIS_HOST, port=6379, decode_responses=True)
vector_client = Redis(host=REDIS_HOST, port=6379, decode_responses=False)


def safe_filename(filename: str) -> str:
    """Return basename only; reject path traversal."""
    name = os.path.basename(filename)
    if not name or name in (".", "..") or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return name


def delete_document_chunks(filename: str) -> int:
    """Remove all vector chunks for a document from Redis."""
    pattern = f"{DOC_PREFIX}{filename}:*"
    deleted = 0
    for key in vector_client.scan_iter(pattern):
        vector_client.delete(key)
        deleted += 1
    return deleted


def escape_tag(value: str) -> str:
    """Escape special characters for RediSearch TAG filters."""
    for char in ("\\", ",", ".", "-", " ", ":", "(", ")", "{", "}", "[", "]", '"', "'", "@"):
        value = value.replace(char, f"\\{char}")
    return value


def build_source_filter(sources: list[str]) -> str:
    escaped = [escape_tag(s) for s in sources]
    if len(escaped) == 1:
        return f"@source:{{{escaped[0]}}}"
    return "@source:{" + " | ".join(escaped) + "}"


def embed_question(question: str) -> bytes:
    response = requests.post(
        f"{OLLAMA_HOST}/api/embed",
        json={"model": EMBED_MODEL, "input": question},
        timeout=30,
    )
    response.raise_for_status()
    vector = response.json()["embeddings"][0]
    return np.array(vector, dtype=np.float32).tobytes()


def retrieval_k(sources: list[str] | None) -> int:
    if sources:
        return RETRIEVAL_K_SCOPED if len(sources) <= 2 else RETRIEVAL_K_DEFAULT
    return RETRIEVAL_K_DEFAULT


def expand_query_terms(question: str) -> list[str]:
    """Document-agnostic significant terms for keyword retrieval."""
    terms = re.findall(r"[\w$]+", question.lower())
    return [t for t in terms if len(t) > 2 and t not in QUERY_STOPWORDS]


def is_summary_query(question: str) -> bool:
    """Detect breakdown/summary-style questions."""
    lower = question.lower()
    if any(term in lower for term in SUMMARY_QUERY_TERMS):
        return True
    if any(phrase in lower for phrase in SUMMARY_QUERY_PHRASES):
        return True
    if "break down" in lower or "break-down" in lower:
        return True
    return False


def is_vague_followup(question: str) -> bool:
    """Detect deictic or meta follow-ups that need conversation-aware retrieval."""
    lower = question.lower()
    if any(phrase in lower for phrase in VAGUE_FOLLOWUP_PHRASES):
        return True
    if "bullet" in lower and ("list" in lower or "update" in lower):
        return True
    terms = re.findall(r"[\w$]+", lower)
    if not terms:
        return False
    stopword_count = sum(1 for t in terms if t in QUERY_STOPWORDS or len(t) <= 2)
    if len(terms) <= 12 and stopword_count / len(terms) >= 0.5:
        deictic = ("this", "that", "these", "those", "it", "all")
        if any(d in terms for d in deictic):
            return True
    return False


def is_explanation_followup(question: str, history: list[dict]) -> bool:
    """Detect follow-ups asking to explain a prior document summary."""
    if not history:
        return False
    if not any(m["role"] == "assistant" for m in history):
        return False
    if is_summary_query(question):
        return False
    lower = question.lower()
    if any(phrase in lower for phrase in VAGUE_FOLLOWUP_PHRASES):
        return True
    return is_vague_followup(question)


def get_last_assistant_message(history: list[dict]) -> str | None:
    for message in reversed(history):
        if message["role"] == "assistant":
            return message["content"]
    return None


def get_prior_user_question(history: list[dict]) -> str:
    for message in reversed(history):
        if message["role"] == "user":
            return message["content"]
    return ""


def build_retrieval_query(question: str, conversation_id: str) -> str:
    """Expand vague follow-ups with the prior user question for better retrieval."""
    history = get_history(conversation_id)
    if is_vague_followup(question) and history:
        prior_user = get_prior_user_question(history)
        if prior_user:
            return f"{prior_user} {question}".strip()
    return question


def extract_key_fields_blocks(content: str) -> str:
    """Pull only [Key fields — ...] headers and their bullet lines from a chunk."""
    blocks: list[str] = []
    lines = content.split("\n")
    index = 0
    while index < len(lines):
        if re.match(r"\[Key fields", lines[index], re.IGNORECASE):
            block_lines = [lines[index]]
            index += 1
            while index < len(lines):
                line = lines[index]
                if line.startswith("- "):
                    block_lines.append(line)
                    index += 1
                elif not line.strip():
                    index += 1
                else:
                    break
            blocks.append("\n".join(block_lines))
        else:
            index += 1
    return "\n\n".join(blocks)


def fetch_key_field_chunks(sources: list[str] | None) -> list[dict]:
    """Return chunks containing only extracted [Key fields] blocks."""
    chunks: list[dict] = []
    for filename in list_indexed_filenames(sources):
        pattern = f"{DOC_PREFIX}{filename}:*"
        for key in vector_client.scan_iter(pattern):
            data = vector_client.hgetall(key)
            chunk = chunk_dict_from_key(key, data)
            if not chunk:
                continue
            extracted = extract_key_fields_blocks(chunk["content"])
            if extracted:
                chunks.append({"source": chunk["source"], "content": extracted})
    return chunks


def search_summary_documents(sources: list[str] | None) -> list[dict]:
    """Retrieve key-field-only chunks for summary queries (doc summary first)."""
    all_key_field = fetch_key_field_chunks(sources)
    if not all_key_field:
        return []

    doc_summaries = [
        c for c in all_key_field if DOC_SUMMARY_MARKER in c["content"].lower()
    ]
    page_summaries = [
        c for c in all_key_field if PAGE_KEY_FIELDS_MARKER in c["content"].lower()
    ]

    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add_chunk(chunk: dict) -> None:
        dedupe_key = (chunk["source"], chunk["content"][:240])
        if dedupe_key in seen:
            return
        seen.add(dedupe_key)
        merged.append(chunk)

    for chunk in doc_summaries:
        add_chunk(chunk)
    for chunk in page_summaries:
        add_chunk(chunk)

    return merged[:RETRIEVAL_K_SCOPED]


def compress_narrative_chunk(content: str, max_chars: int = NARRATIVE_SNIPPET_MAX_CHARS) -> str:
    """Compress a page chunk to lead content for narrative document summaries."""
    page_header = ""
    parts: list[str] = []
    char_count = 0

    for line in content.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("--- Page "):
            page_header = stripped
            continue
        if re.match(r"\[Key fields", stripped, re.IGNORECASE):
            continue
        if stripped.count(".") >= 10 and len(stripped) > 40:
            continue

        addition = stripped if not parts else f" {stripped}"
        if char_count + len(addition) > max_chars:
            remaining = max_chars - char_count
            if remaining > 20:
                parts.append(addition[:remaining].rstrip())
            break
        parts.append(addition)
        char_count += len(addition)

    body = "".join(parts).strip()
    if not body:
        return ""
    if page_header:
        return f"{page_header}\n{body}"
    return body


def build_summary_context(chunks: list[dict]) -> str:
    """Assemble compact, document-specific context for summary queries."""
    if not chunks:
        return SUMMARY_EMPTY_CONTEXT

    sections: list[str] = []
    for chunk in chunks:
        key_fields = extract_key_fields_blocks(chunk["content"])
        if key_fields:
            sections.append(f"[{chunk['source']}]\n{key_fields}")
            continue
        compressed = compress_narrative_chunk(chunk["content"])
        if compressed:
            sections.append(f"[{chunk['source']}]\n{compressed}")

    if not sections:
        return SUMMARY_EMPTY_CONTEXT
    return "\n\n".join(sections)


def filter_outcome_critical_lines(
    key_fields_text: str, max_lines: int = EXPLANATION_MAX_FACT_LINES
) -> list[str]:
    """Keep bullet lines most relevant to overall document outcome."""
    critical: list[str] = []
    for line in key_fields_text.split("\n"):
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        if OUTCOME_FIELD_PATTERN.search(stripped):
            critical.append(stripped)

    if len(critical) >= 3:
        return critical[:max_lines]

    for line in key_fields_text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("- ") and stripped not in critical:
            critical.append(stripped)
        if len(critical) >= max_lines:
            break
    return critical[:max_lines]


def build_explanation_context(chunks: list[dict]) -> str:
    """Compact outcome-critical fact sheet for interpretation follow-ups."""
    if not chunks:
        return SUMMARY_EMPTY_CONTEXT

    sections: list[str] = []
    for chunk in chunks:
        key_fields = extract_key_fields_blocks(chunk["content"])
        if not key_fields:
            continue
        critical = filter_outcome_critical_lines(key_fields)
        if critical:
            sections.append(f"[{chunk['source']}]\n" + "\n".join(critical))

    if not sections:
        return build_summary_context(chunks)
    return "\n\n".join(sections)


def ollama_generate_payload(
    prompt: str, stream: bool, explanation_mode: bool = False
) -> dict:
    """Build Ollama /api/generate request body with mode-specific options."""
    payload: dict = {"model": CHAT_MODEL, "prompt": prompt, "stream": stream}
    if explanation_mode:
        payload["options"] = {
            "temperature": EXPLANATION_TEMPERATURE,
            "repeat_penalty": EXPLANATION_REPEAT_PENALTY,
        }
    return payload


def fetch_document_summary_chunks(sources: list[str] | None) -> list[dict]:
    """Return document-level key-field summary chunks for scoped sources."""
    summaries: list[dict] = []
    for filename in list_indexed_filenames(sources):
        pattern = f"{DOC_PREFIX}{filename}:*"
        for key in vector_client.scan_iter(pattern):
            data = vector_client.hgetall(key)
            chunk = chunk_dict_from_key(key, data)
            if not chunk:
                continue
            if DOC_SUMMARY_MARKER in chunk["content"].lower():
                summaries.append(chunk)
    return summaries


def prepend_document_summary_chunks(
    hits: list[dict], sources: list[str] | None, max_k: int
) -> list[dict]:
    """Ensure document summary chunks appear first for breakdown/summary queries."""
    summary_chunks = fetch_document_summary_chunks(sources)
    if not summary_chunks:
        return hits

    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for chunk in summary_chunks + hits:
        key = (chunk["source"], chunk["content"][:240])
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)
    return merged[:max_k]


def chunk_dict_from_key(key: bytes, data: dict) -> dict | None:
    source = data.get(b"source") or data.get("source")
    content = data.get(b"content") or data.get("content")
    if source is None or content is None:
        return None
    if isinstance(source, bytes):
        source = source.decode("utf-8")
    if isinstance(content, bytes):
        content = content.decode("utf-8")
    return {"content": content, "source": source}


def list_indexed_filenames(sources: list[str] | None) -> list[str]:
    if sources:
        return sources
    filenames = set()
    for key in vector_client.scan_iter(f"{DOC_PREFIX}*"):
        key_str = key.decode("utf-8") if isinstance(key, bytes) else key
        rest = key_str.removeprefix(DOC_PREFIX)
        filename = rest.rsplit(":", 1)[0]
        if filename:
            filenames.add(filename)
    return sorted(filenames)


def search_keyword(question: str, sources: list[str] | None, limit: int = 12) -> list[dict]:
    terms = expand_query_terms(question)
    if not terms:
        return []

    scored = []
    for filename in list_indexed_filenames(sources):
        pattern = f"{DOC_PREFIX}{filename}:*"
        for key in vector_client.scan_iter(pattern):
            data = vector_client.hgetall(key)
            chunk = chunk_dict_from_key(key, data)
            if not chunk:
                continue
            clower = chunk["content"].lower()
            score = sum(1 for term in terms if term in clower)
            if "[key fields" in clower:
                score += 3
            if score > 0:
                scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for _, chunk in scored[:limit]]


def merge_chunks(
    vector_hits: list[dict], keyword_hits: list[dict], max_k: int
) -> list[dict]:
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for chunk in keyword_hits + vector_hits:
        key = (chunk["source"], chunk["content"][:240])
        if key in seen:
            continue
        seen.add(key)
        merged.append(chunk)

    merged.sort(key=lambda c: 0 if "[Key fields" in c["content"] else 1)
    return merged[:max_k]


def search_vector(
    question: str, k: int, sources: list[str] | None
) -> list[dict]:
    query_vector = embed_question(question)
    if sources:
        source_filter = build_source_filter(sources)
        query_str = f"({source_filter})=>[KNN {k} @embedding $vec AS score]"
    else:
        query_str = f"*=>[KNN {k} @embedding $vec AS score]"

    query = (
        Query(query_str)
        .sort_by("score")
        .return_fields("content", "source", "score")
        .dialect(2)
    )
    results = vector_client.ft(INDEX_NAME).search(query, query_params={"vec": query_vector})
    chunks = []
    for doc in results.docs:
        source = doc.source
        if isinstance(source, bytes):
            source = source.decode("utf-8")
        content = doc.content
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        chunks.append({"content": content, "source": source})
    return chunks


def search_documents(
    question: str, k: int | None = None, sources: list[str] | None = None
) -> list[dict]:
    if is_summary_query(question):
        summary_hits = search_summary_documents(sources)
        if summary_hits:
            return summary_hits

    if k is None:
        k = retrieval_k(sources)
    vector_hits = search_vector(question, k=k, sources=sources)
    keyword_hits = search_keyword(question, sources=sources, limit=k)
    hits = merge_chunks(vector_hits, keyword_hits, max_k=k)
    if is_summary_query(question):
        hits = prepend_document_summary_chunks(hits, sources, max_k=k)
    return hits


def summarize_sources(chunks: list[dict]) -> list[dict]:
    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk["source"]] = counts.get(chunk["source"], 0) + 1
    return [{"filename": name, "chunks": count} for name, count in counts.items()]


def get_history(conversation_id: str) -> list[dict]:
    raw = redis_client.lrange(f"{HISTORY_PREFIX}{conversation_id}", 0, -1)
    return [json.loads(item) for item in raw]


def append_to_history(conversation_id: str, role: str, content: str):
    key = f"{HISTORY_PREFIX}{conversation_id}"
    redis_client.rpush(key, json.dumps({"role": role, "content": content}))
    redis_client.ltrim(key, -MAX_HISTORY_MESSAGES, -1)


def conversation_meta_key(conversation_id: str) -> str:
    return f"{CONVERSATION_META_PREFIX}{conversation_id}:meta"


def init_indexing_job(filename: str):
    now = time.time()
    redis_client.hset(
        f"{INDEXING_PREFIX}{filename}",
        mapping={
            "status": "pending",
            "total_chunks": 0,
            "indexed_chunks": 0,
            "started_at": now,
            "completed_at": "",
            "error": "",
            "ocr_used": "false",
        },
    )


def count_document_chunks(filename: str) -> int:
    pattern = f"{DOC_PREFIX}{filename}:*"
    return sum(1 for _ in vector_client.scan_iter(pattern))


def parse_sources_field(raw: str | None) -> list[str]:
    if not raw:
        return []
    names = []
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        name = os.path.basename(piece)
        if name and name not in (".", ".."):
            names.append(name)
    return names


def format_sources_field(sources: list[str]) -> str:
    return ",".join(sources)


def get_conversation_sources(conversation_id: str) -> list[str]:
    raw = redis_client.hget(conversation_meta_key(conversation_id), "sources")
    return parse_sources_field(raw)


def set_conversation_sources(conversation_id: str, sources: list[str] | None):
    meta_key = conversation_meta_key(conversation_id)
    if not redis_client.exists(meta_key):
        create_conversation_record(conversation_id)
    redis_client.hset(meta_key, "sources", format_sources_field(sources or []))


def build_indexing_status(filename: str) -> dict:
    data = redis_client.hgetall(f"{INDEXING_PREFIX}{filename}")
    if not data:
        return {
            "filename": filename,
            "status": "unknown",
            "progress_percent": 0,
            "elapsed_sec": 0,
            "eta_sec": None,
            "slow_warning": False,
            "error": "",
            "ocr_used": False,
        }

    status = data.get("status", "unknown")
    total_chunks = int(data.get("total_chunks") or 0)
    indexed_chunks = int(data.get("indexed_chunks") or 0)
    started_at = float(data.get("started_at") or time.time())
    completed_at = data.get("completed_at")
    error = data.get("error") or ""
    ocr_used = (data.get("ocr_used") or "false").lower() == "true"

    if completed_at:
        elapsed_sec = float(completed_at) - started_at
    else:
        elapsed_sec = time.time() - started_at

    if total_chunks > 0:
        progress_percent = round(indexed_chunks / total_chunks * 100)
    else:
        progress_percent = 0

    slow_warning = status in ACTIVE_INDEXING_STATUSES and elapsed_sec >= INDEXING_SLOW_THRESHOLD_SEC

    eta_sec = None
    if status in ACTIVE_INDEXING_STATUSES and indexed_chunks > 0 and total_chunks > indexed_chunks:
        eta_sec = int((elapsed_sec / indexed_chunks) * (total_chunks - indexed_chunks))

    return {
        "filename": filename,
        "status": status,
        "progress_percent": progress_percent,
        "elapsed_sec": round(elapsed_sec, 1),
        "eta_sec": eta_sec,
        "slow_warning": slow_warning,
        "error": error,
        "ocr_used": ocr_used,
    }


def build_document_record(filename: str) -> dict:
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    indexing = build_indexing_status(filename)
    size_bytes = os.path.getsize(filepath) if os.path.isfile(filepath) else 0
    chunk_count = count_document_chunks(filename)
    indexing_key = f"{INDEXING_PREFIX}{filename}"
    completed_at = redis_client.hget(indexing_key, "completed_at")
    file_fp = redis_client.hget(indexing_key, "file_fingerprint")
    return {
        "filename": filename,
        "size_bytes": size_bytes,
        "status": indexing["status"],
        "progress_percent": indexing["progress_percent"],
        "chunk_count": chunk_count,
        "ocr_used": indexing["ocr_used"],
        "error": indexing["error"],
        "completed_at": float(completed_at) if completed_at else None,
        "file_fingerprint": file_fp or None,
    }


def normalize_conversation_id(conversation_id: str | None) -> str:
    """Return a non-empty conversation id or raise 400."""
    if conversation_id is None:
        raise HTTPException(status_code=400, detail="conversation_id is required")
    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise HTTPException(status_code=400, detail="conversation_id is required")
    return conversation_id


def create_conversation_record(conversation_id: str | None = None) -> str:
    if not conversation_id or not str(conversation_id).strip():
        conversation_id = str(uuid.uuid4())
    else:
        conversation_id = str(conversation_id).strip()
    now = time.time()
    redis_client.hset(
        conversation_meta_key(conversation_id),
        mapping={
            "title": "New chat",
            "created_at": now,
            "updated_at": now,
        },
    )
    redis_client.zadd(CONVERSATIONS_ZSET, {conversation_id: now})
    prune_old_conversations()
    return conversation_id


def delete_conversation_record(conversation_id: str):
    redis_client.delete(f"{HISTORY_PREFIX}{conversation_id}")
    redis_client.delete(conversation_meta_key(conversation_id))
    redis_client.zrem(CONVERSATIONS_ZSET, conversation_id)


def conversation_exists(conversation_id: str) -> bool:
    if redis_client.zscore(CONVERSATIONS_ZSET, conversation_id) is not None:
        return True
    return bool(redis_client.exists(conversation_meta_key(conversation_id)))


def prune_old_conversations():
    count = redis_client.zcard(CONVERSATIONS_ZSET)
    if count <= MAX_STORED_CONVERSATIONS:
        return
    overflow = count - MAX_STORED_CONVERSATIONS
    oldest = redis_client.zrange(CONVERSATIONS_ZSET, 0, overflow - 1)
    for conversation_id in oldest:
        delete_conversation_record(conversation_id)


def touch_conversation(conversation_id: str):
    now = time.time()
    redis_client.hset(conversation_meta_key(conversation_id), "updated_at", now)
    redis_client.zadd(CONVERSATIONS_ZSET, {conversation_id: now})


def maybe_set_conversation_title(conversation_id: str, question: str):
    meta_key = conversation_meta_key(conversation_id)
    if not redis_client.exists(meta_key):
        create_conversation_record(conversation_id)
    title = redis_client.hget(meta_key, "title")
    if title == "New chat":
        truncated = question[:48] + ("…" if len(question) > 48 else "")
        redis_client.hset(meta_key, "title", truncated)
    touch_conversation(conversation_id)


@app.get("/health")
def health():
    return {"status": "Mino's front door is open"}


@app.post("/conversations")
def new_conversation():
    conversation_id = create_conversation_record()
    return {"conversation_id": conversation_id}


@app.get("/conversations")
def list_conversations(limit: int = MAX_RECENT_CONVERSATIONS):
    limit = max(1, min(limit, MAX_STORED_CONVERSATIONS))
    ids = redis_client.zrevrange(CONVERSATIONS_ZSET, 0, limit - 1)
    conversations = []
    for conversation_id in ids:
        if not conversation_id or not str(conversation_id).strip():
            delete_conversation_record(conversation_id)
            continue
        meta = redis_client.hgetall(conversation_meta_key(conversation_id))
        if not meta:
            continue
        conversations.append(
            {
                "conversation_id": conversation_id,
                "title": meta.get("title", "New chat"),
                "created_at": float(meta.get("created_at", 0)),
                "updated_at": float(meta.get("updated_at", 0)),
            }
        )
    return {
        "conversations": conversations,
        "limit": limit,
        "total": redis_client.zcard(CONVERSATIONS_ZSET),
    }


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation_id = normalize_conversation_id(conversation_id)
    if not conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "messages": get_history(conversation_id),
        "sources": get_conversation_sources(conversation_id),
    }


class ConversationSourcesUpdate(BaseModel):
    sources: list[str] = []


@app.put("/conversations/{conversation_id}/sources")
def update_conversation_sources(conversation_id: str, body: ConversationSourcesUpdate):
    conversation_id = normalize_conversation_id(conversation_id)
    meta_key = conversation_meta_key(conversation_id)
    if not redis_client.exists(meta_key):
        raise HTTPException(status_code=404, detail="Conversation not found")
    sources = [safe_filename(name) for name in body.sources]
    set_conversation_sources(conversation_id, sources)
    touch_conversation(conversation_id)
    return {"conversation_id": conversation_id, "sources": sources}


@app.delete("/conversations/")
def delete_blank_conversation():
    """Remove legacy/corrupt conversations stored with an empty id."""
    meta_key = conversation_meta_key("")
    history_key = f"{HISTORY_PREFIX}"
    if not redis_client.exists(meta_key) and not redis_client.exists(history_key):
        raise HTTPException(status_code=404, detail="Conversation not found")
    delete_conversation_record("")
    return {"status": "deleted", "conversation_id": ""}


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    conversation_id = normalize_conversation_id(conversation_id)
    meta_key = conversation_meta_key(conversation_id)
    history_key = f"{HISTORY_PREFIX}{conversation_id}"
    if not redis_client.exists(meta_key) and not redis_client.exists(history_key):
        raise HTTPException(status_code=404, detail="Conversation not found")
    delete_conversation_record(conversation_id)
    return {"status": "deleted", "conversation_id": conversation_id}


@app.get("/documents")
def list_documents():
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    filenames = set()
    for name in os.listdir(UPLOAD_FOLDER):
        if name.lower().endswith(".pdf"):
            filenames.add(name)

    for key in redis_client.scan_iter(f"{INDEXING_PREFIX}*"):
        name = key.removeprefix(INDEXING_PREFIX)
        if name.lower().endswith(".pdf"):
            filenames.add(name)

    documents = [build_document_record(name) for name in filenames]
    documents.sort(
        key=lambda d: (d["completed_at"] or 0, d["filename"]),
        reverse=True,
    )
    return {"documents": documents, "total": len(documents)}


@app.get("/documents/{filename}")
def get_document(filename: str):
    name = safe_filename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, name)
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Document not found")
    return FileResponse(filepath, media_type="application/pdf", filename=name)


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    name = safe_filename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, name)
    indexing_key = f"{INDEXING_PREFIX}{name}"

    if not os.path.isfile(filepath) and not redis_client.exists(indexing_key):
        chunk_count = count_document_chunks(name)
        if chunk_count == 0:
            raise HTTPException(status_code=404, detail="Document not found")

    if os.path.isfile(filepath):
        os.remove(filepath)

    delete_document_chunks(name)
    redis_client.delete(indexing_key)

    return {"status": "deleted", "filename": name}


@app.post("/documents/{filename}/reindex")
def reindex_document(filename: str):
    name = safe_filename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, name)
    if not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail="Document not found")

    delete_document_chunks(name)
    now = time.time()
    redis_client.hset(
        f"{INDEXING_PREFIX}{name}",
        mapping={
            "status": "pending",
            "total_chunks": 0,
            "indexed_chunks": 0,
            "started_at": now,
            "completed_at": "",
            "error": "",
            "ocr_used": "false",
            "file_fingerprint": "",
        },
    )
    os.utime(filepath, None)
    return {"status": "reindex_requested", "filename": name}


@app.get("/indexing/status")
def indexing_status(filenames: str = ""):
    if not filenames.strip():
        return {"jobs": []}
    names = [name.strip() for name in filenames.split(",") if name.strip()]
    return {"jobs": [build_indexing_status(name) for name in names]}


@app.get("/indexing/active")
def indexing_active():
    jobs = []
    for key in redis_client.scan_iter(f"{INDEXING_PREFIX}*"):
        filename = key.removeprefix(INDEXING_PREFIX)
        job = build_indexing_status(filename)
        if job["status"] in ACTIVE_INDEXING_STATUSES:
            jobs.append(job)
    return {"jobs": jobs}


@app.post("/upload")
def upload_pdfs(files: list[UploadFile] = File(...)):
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    uploaded = []
    for file in files:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only PDF files are accepted: {file.filename!r}")

        filename = os.path.basename(file.filename)
        destination = os.path.join(UPLOAD_FOLDER, filename)
        with open(destination, "wb") as f:
            shutil.copyfileobj(file.file, f)
        init_indexing_job(filename)
        uploaded.append(filename)

    if not uploaded:
        raise HTTPException(status_code=400, detail="No files provided")

    return {
        "filenames": uploaded,
        "status": "uploaded, indexing will pick them up shortly",
    }


def parse_source_list(sources: str) -> list[str] | None:
    if not sources.strip():
        return None
    return [safe_filename(s.strip()) for s in sources.split(",") if s.strip()]


def resolve_source_list(sources: str, conversation_id: str) -> list[str] | None:
    """Use request sources when provided; otherwise fall back to conversation scope."""
    parsed = parse_source_list(sources)
    if parsed is not None:
        return parsed
    conv_sources = get_conversation_sources(conversation_id)
    return conv_sources if conv_sources else None


def retrieve_and_build_context(
    question: str,
    conversation_id: str,
    source_list: list[str] | None,
) -> tuple[list[dict], str, bool, bool]:
    """Return chunks, context text, summary_mode, and explanation_mode."""
    history = get_history(conversation_id)
    summary_mode = is_summary_query(question)
    explanation_mode = is_explanation_followup(question, history)

    if explanation_mode:
        chunks = search_summary_documents(source_list)
        return chunks, build_explanation_context(chunks), False, True

    if summary_mode:
        chunks = search_documents(question, sources=source_list)
        return chunks, build_summary_context(chunks), True, False

    retrieval_query = build_retrieval_query(question, conversation_id)
    chunks = search_documents(retrieval_query, sources=source_list)
    return chunks, build_context(chunks), False, False


def build_context(relevant_chunks: list) -> str:
    if relevant_chunks:
        return "\n\n".join(
            f"[{chunk['source']}]\n{chunk['content']}" for chunk in relevant_chunks
        )
    return "No matching documents found."


def build_rag_prompt(
    question: str,
    conversation_id: str,
    source_list: list[str] | None,
    context: str,
    partial_answer: str = "",
    summary_mode: bool = False,
    explanation_mode: bool = False,
    prior_analysis: str | None = None,
) -> str:
    history = get_history(conversation_id)
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history)

    source_scope = ""
    if source_list:
        source_scope = f"\nSearch limited to: {', '.join(source_list)}\n"

    continuation = ""
    if partial_answer:
        continuation = f"""
You were answering the question below but were interrupted. Continue seamlessly from where you left off. Do not repeat what you already wrote.

Already written:
{partial_answer}

"""

    if explanation_mode:
        task_instructions = """The user already received a factual summary. They now want a plain-English CONCLUSION — what it means overall, not a repeat of every line.

You MUST:
- Start with one "Bottom line:" sentence stating the overall outcome (refund, balance due, or neutral)
- Follow with 3–5 short bullets interpreting the most important figures (income, tax owed, payments)
- Compare key numbers when relevant (e.g., total tax $0 vs total payments $9)
- Keep the total response under ~150 words
- Use only information supported by the context and prior summary below

You MUST NOT:
- Repeat the prior summary line-by-line or field-by-field
- List every form line from the context
- Use phrasing like "The value is..." for each field
- Describe what this type of document generally contains or how documents like this are usually structured
- Give generic advice about filing, double-checking, or consulting professionals when the context has specific figures
- Refer to images, photos, or attachments unless they appear in the context
- Invent facts, numbers, or citations not supported by the context

Example:
BAD: "Total Income (Line 9): The value is $4,094."
GOOD: "Bottom line: You likely receive a small refund — tax owed is $0 and you paid/withheld $9."
"""
    elif summary_mode:
        task_instructions = """The user wants a factual summary of THIS specific uploaded document or documents.

You MUST:
- Summarize only what appears in the context below—names, numbers, dates, figures, headings, and key points
- Use bullet points organized by sections or topics that appear in the context
- Quote exact values from the context when reporting figures, dates, or identifiers
- If multiple documents are in scope, summarize each one separately under its filename
- Use only information supported by the context

You MUST NOT:
- Describe what this type of document generally contains or how documents like this are usually structured
- Say information is missing, unclear, or not visible if it appears in the context below
- Give meta-commentary about the document collection, process, or what the user should do next
- Tell the user to compile, review, or gather information themselves
- Invent facts, numbers, or citations not supported by the context

If the context is sparse:
- Summarize only what is present
- State clearly what is not available in the indexed excerpts—do not fill gaps with generic knowledge"""
    else:
        task_instructions = """You answer questions using ONLY the context below from uploaded documents.

Intent and terminology:
- Understand what the user is asking, even if their wording differs from the document.
- If the user uses a synonym, paraphrase, or informal term, find the closest matching label, heading, or field in the context and answer from that.
- When you match by synonym rather than exact wording, say so briefly (e.g. "The document labels this as 'total income': $4,094").

Values and formatting:
- Context may show "label => value" pairs. The value after => is the figure or text to report.
- Context may also include "[Key fields — Page N]" blocks with pre-extracted label: value pairs—prefer these when present.
- When the context contains specific numbers, dates, or names that answer the question, quote them exactly.
- Do not tell the user where to look in a document—give the value directly.
- If multiple fields could answer the question, pick the best match for the user's intent and mention alternatives only if genuinely ambiguous.

Conversation:
- Use the conversation history to resolve follow-up questions and pronouns.
- For follow-ups asking what something means, explain specific values from the context in short bullets.

Grounding:
- Do not invent facts, numbers, or citations not supported by the context.
- If the context truly lacks the information—even after considering synonyms—say so clearly.

You MUST NOT:
- Describe generic document structure or filing processes when the context has specific figures
- Give "double-check" or "consult a professional" filler when the context answers the question
- Refer to images, photos, or attachments unless they appear in the context"""

    prior_block = ""
    if prior_analysis and explanation_mode:
        prior_block = f"""
Prior summary to interpret (do not repeat line-by-line; synthesize a conclusion):
{prior_analysis}

"""

    return f"""{task_instructions}
{source_scope}
Conversation so far:
{history_text}

Context:
{context}
{prior_block}{continuation}
Question: {question}"""


def sse_event(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


@app.post("/ask")
def ask(question: str, conversation_id: str, sources: str = ""):
    conversation_id = normalize_conversation_id(conversation_id)
    maybe_set_conversation_title(conversation_id, question)

    source_list = resolve_source_list(sources, conversation_id)
    if parse_source_list(sources) is not None:
        set_conversation_sources(conversation_id, source_list)
    relevant_chunks, context, summary_mode, explanation_mode = retrieve_and_build_context(
        question, conversation_id, source_list
    )
    history = get_history(conversation_id)
    prior_analysis = get_last_assistant_message(history) if explanation_mode else None
    prompt = build_rag_prompt(
        question,
        conversation_id,
        source_list,
        context,
        summary_mode=summary_mode,
        explanation_mode=explanation_mode,
        prior_analysis=prior_analysis,
    )

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json=ollama_generate_payload(prompt, stream=False, explanation_mode=explanation_mode),
            timeout=300,
        )
        response.raise_for_status()
        answer = response.json().get("response")
        if not answer:
            raise HTTPException(status_code=502, detail="Ollama returned an empty response.")
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not reach Ollama. Make sure it is running with the gemma4 model.",
        ) from exc

    append_to_history(conversation_id, "user", question)
    append_to_history(conversation_id, "assistant", answer)
    touch_conversation(conversation_id)

    return {
        "answer": answer,
        "sources_used": summarize_sources(relevant_chunks),
        "chunks_retrieved": len(relevant_chunks),
    }


@app.post("/ask/stream")
async def ask_stream(
    request: Request,
    question: str,
    conversation_id: str,
    sources: str = "",
    partial_answer: str = "",
):
    async def event_stream():
        try:
            # Send bytes immediately so the client is not blocked on RAG + Ollama connect.
            yield sse_event({"type": "status", "phase": "searching"})

            validated_id = normalize_conversation_id(conversation_id)
            maybe_set_conversation_title(validated_id, question)
            source_list = resolve_source_list(sources, validated_id)
            if parse_source_list(sources) is not None:
                set_conversation_sources(validated_id, source_list)
            relevant_chunks, context, summary_mode, explanation_mode = (
                await asyncio.to_thread(
                    retrieve_and_build_context, question, validated_id, source_list
                )
            )
            history = get_history(validated_id)
            prior_analysis = (
                get_last_assistant_message(history) if explanation_mode else None
            )
            prompt = build_rag_prompt(
                question,
                validated_id,
                source_list,
                context,
                partial_answer=partial_answer,
                summary_mode=summary_mode,
                explanation_mode=explanation_mode,
                prior_analysis=prior_analysis,
            )
            sources_used = summarize_sources(relevant_chunks)
            chunks_retrieved = len(relevant_chunks)

            if not partial_answer:
                append_to_history(validated_id, "user", question)

            yield sse_event({"type": "status", "phase": "generating"})

            full_parts: list[str] = []
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as client:
                    async with client.stream(
                        "POST",
                        f"{OLLAMA_HOST}/api/generate",
                        json=ollama_generate_payload(
                            prompt, stream=True, explanation_mode=explanation_mode
                        ),
                    ) as ollama_resp:
                        ollama_resp.raise_for_status()
                        async for line in ollama_resp.aiter_lines():
                            if await request.is_disconnected():
                                break
                            if not line:
                                continue
                            chunk = json.loads(line)
                            token = chunk.get("response") or ""
                            if token:
                                full_parts.append(token)
                                yield sse_event({"type": "token", "content": token})
                            if chunk.get("done"):
                                break
            except httpx.RequestError:
                yield sse_event({
                    "type": "error",
                    "detail": "Could not reach Ollama. Make sure it is running with the gemma4 model.",
                })
                return

            if await request.is_disconnected():
                return

            answer = partial_answer + "".join(full_parts)
            if answer:
                append_to_history(validated_id, "assistant", answer)
                touch_conversation(validated_id)

            yield sse_event({
                "type": "done",
                "sources_used": sources_used,
                "chunks_retrieved": chunks_retrieved,
            })
        except Exception as exc:
            yield sse_event({
                "type": "error",
                "detail": f"Request failed: {exc}",
            })

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


app.mount("/", StaticFiles(directory="/app/static", html=True), name="static")

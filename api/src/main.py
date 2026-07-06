# api/src/main.py

import os
import json
import shutil
import uuid
import numpy as np
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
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
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "gemma4"
INDEX_NAME = "mino_docs"
UPLOAD_FOLDER = "/app/documents"
HISTORY_PREFIX = "history:"
MAX_HISTORY_MESSAGES = 20

redis_client = Redis(host=REDIS_HOST, port=6379, decode_responses=True)
vector_client = Redis(host=REDIS_HOST, port=6379, decode_responses=False)


def embed_question(question: str) -> bytes:
    response = requests.post(
        f"{OLLAMA_HOST}/api/embed",
        json={"model": EMBED_MODEL, "input": question},
        timeout=30,
    )
    response.raise_for_status()
    vector = response.json()["embeddings"][0]
    return np.array(vector, dtype=np.float32).tobytes()


def search_documents(question: str, k: int = 3) -> list[str]:
    query_vector = embed_question(question)
    query = (
        Query(f"*=>[KNN {k} @embedding $vec AS score]")
        .sort_by("score")
        .return_fields("content", "source", "score")
        .dialect(2)
    )
    results = vector_client.ft(INDEX_NAME).search(query, query_params={"vec": query_vector})
    return [doc.content for doc in results.docs]


def get_history(conversation_id: str) -> list[dict]:
    raw = redis_client.lrange(f"{HISTORY_PREFIX}{conversation_id}", 0, -1)
    return [json.loads(item) for item in raw]


def append_to_history(conversation_id: str, role: str, content: str):
    key = f"{HISTORY_PREFIX}{conversation_id}"
    redis_client.rpush(key, json.dumps({"role": role, "content": content}))
    # Trim to the most recent MAX_HISTORY_MESSAGES, oldest messages drop off automatically
    redis_client.ltrim(key, -MAX_HISTORY_MESSAGES, -1)


@app.get("/health")
def health():
    return {"status": "Mino's front door is open"}


@app.post("/conversations")
def new_conversation():
    conversation_id = str(uuid.uuid4())
    return {"conversation_id": conversation_id}


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    return {"messages": get_history(conversation_id)}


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
        uploaded.append(filename)

    if not uploaded:
        raise HTTPException(status_code=400, detail="No files provided")

    return {
        "filenames": uploaded,
        "status": "uploaded, indexing will pick them up shortly",
    }


@app.post("/ask")
def ask(question: str, conversation_id: str):
    relevant_chunks = search_documents(question)
    context = "\n\n".join(relevant_chunks) if relevant_chunks else "No matching documents found."

    history = get_history(conversation_id)
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history)

    prompt = f"""Answer the question using only the context below. If the context doesn't contain the answer, say so.

Conversation so far:
{history_text}

Context:
{context}

Question: {question}"""

    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
    )
    answer = response.json().get("response")

    append_to_history(conversation_id, "user", question)
    append_to_history(conversation_id, "assistant", answer)

    return {"answer": answer, "sources_used": len(relevant_chunks)}


app.mount("/", StaticFiles(directory="/app/static", html=True), name="static")
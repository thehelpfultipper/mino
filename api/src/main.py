# api/src/main.py

import os
import numpy as np
import requests
from fastapi import FastAPI
from redis import Redis
from redis.commands.search.query import Query

app = FastAPI()

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
REDIS_HOST = os.environ.get("REDIS_HOST", "vector-db")
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "gemma4"
INDEX_NAME = "mino_docs"

redis_client = Redis(host=REDIS_HOST, port=6379, decode_responses=False)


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
    results = redis_client.ft(INDEX_NAME).search(query, query_params={"vec": query_vector})
    return [doc.content for doc in results.docs]


@app.get("/health")
def health():
    return {"status": "Mino's front door is open"}


@app.post("/ask")
def ask(question: str):
    relevant_chunks = search_documents(question)
    context = "\n\n".join(relevant_chunks) if relevant_chunks else "No matching documents found."

    prompt = f"""Answer the question using only the context below. If the context doesn't contain the answer, say so.

Context:
{context}

Question: {question}"""

    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={"model": CHAT_MODEL, "prompt": prompt, "stream": False},
    )
    return {"answer": response.json().get("response"), "sources_used": len(relevant_chunks)}
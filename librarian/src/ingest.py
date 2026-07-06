# librarian/src/ingest.py

import os
import time
import requests
import numpy as np
from pypdf import PdfReader
from redis import Redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
REDIS_HOST = os.environ.get("REDIS_HOST", "vector-db")
WATCH_FOLDER = "/app/documents"
EMBED_MODEL = "nomic-embed-text"
VECTOR_DIM = 768
INDEX_NAME = "mino_docs"
DOC_PREFIX = "doc:"

redis_client = Redis(host=REDIS_HOST, port=6379, decode_responses=False)


def ensure_index():
    """Create the vector index once, if it doesn't already exist."""
    try:
        redis_client.ft(INDEX_NAME).info()
        print(f"Index '{INDEX_NAME}' already exists, skipping creation.")
    except Exception:
        schema = (
            TextField("content"),
            TextField("source"),
            VectorField(
                "embedding",
                "HNSW",
                {
                    "TYPE": "FLOAT32",
                    "DIM": VECTOR_DIM,
                    "DISTANCE_METRIC": "COSINE",
                    "M": 16,
                    "EF_CONSTRUCTION": 200,
                },
            ),
        )
        definition = IndexDefinition(prefix=[DOC_PREFIX], index_type=IndexType.HASH)
        redis_client.ft(INDEX_NAME).create_index(fields=schema, definition=definition)
        print(f"Created index '{INDEX_NAME}'.")


def chunk_text(text: str, max_chars: int = 1000) -> list[str]:
    """Split text into rough chunks so embeddings stay meaningful and small."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) < max_chars:
            current += " " + para
        else:
            if current:
                chunks.append(current.strip())
            current = para
    if current:
        chunks.append(current.strip())
    return chunks


def get_embedding(text: str) -> list[float]:
    """Call Ollama's embed endpoint and return a single embedding vector."""
    response = requests.post(
        f"{OLLAMA_HOST}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["embeddings"][0]


def index_pdf(filepath: str):
    """Read a PDF, chunk it, embed each chunk, and store it in Redis."""
    filename = os.path.basename(filepath)
    print(f"Indexing {filename}...")

    reader = PdfReader(filepath)
    full_text = "\n\n".join(page.extract_text() or "" for page in reader.pages)

    chunks = chunk_text(full_text)
    if not chunks:
        print(f"No extractable text found in {filename}, skipping.")
        return

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        vector_bytes = np.array(embedding, dtype=np.float32).tobytes()
        key = f"{DOC_PREFIX}{filename}:{i}"
        redis_client.hset(
            key,
            mapping={
                "content": chunk,
                "source": filename,
                "embedding": vector_bytes,
            },
        )

    print(f"Indexed {filename} as {len(chunks)} chunk(s).")


class PDFHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(".pdf"):
            # Give the file a moment to finish writing to disk before reading it
            time.sleep(1)
            index_pdf(event.src_path)


def index_existing_files():
    """Catch any PDFs already sitting in the folder before watching started."""
    for filename in os.listdir(WATCH_FOLDER):
        if filename.lower().endswith(".pdf"):
            index_pdf(os.path.join(WATCH_FOLDER, filename))


if __name__ == "__main__":
    ensure_index()
    index_existing_files()

    event_handler = PDFHandler()
    observer = Observer()
    observer.schedule(event_handler, WATCH_FOLDER, recursive=False)
    observer.start()
    print(f"Mino's Librarian is watching {WATCH_FOLDER} for new PDFs.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
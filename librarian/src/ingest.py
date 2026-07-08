# librarian/src/ingest.py

import hashlib
import io
import os
import re
import time
import requests
import numpy as np
import fitz
import pytesseract
from PIL import Image
from redis import Redis
from redis.commands.search.field import TextField, TagField, VectorField
from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://host.docker.internal:11434")
REDIS_HOST = os.environ.get("REDIS_HOST", "vector-db")
WATCH_FOLDER = "/app/documents"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
VECTOR_DIM = 768
INDEX_NAME = "mino_docs_v2"
DOC_PREFIX = "doc:"
INDEXING_PREFIX = "indexing:"
MIN_PAGE_TEXT_CHARS = 30
OCR_RENDER_DPI = 200
OCR_MIN_CONFIDENCE = 40
LAYOUT_Y_TOLERANCE = 8
LAYOUT_VALUE_X_RATIO = 0.62
CHUNK_MAX_CHARS = 1200
DOC_SUMMARY_MIN_FIELDS = 3
DOC_SUMMARY_MAX_FIELDS = 20
INDEXING_STALE_SEC = 600
PARSER_VERSION = "7"

redis_client = Redis(host=REDIS_HOST, port=6379, decode_responses=False)
meta_client = Redis(host=REDIS_HOST, port=6379, decode_responses=True)


def indexing_key(filename: str) -> str:
    return f"{INDEXING_PREFIX}{filename}"


def set_indexing_status(filename: str, **fields):
    key = indexing_key(filename)
    if not meta_client.exists(key):
        meta_client.hset(
            key,
            mapping={
                "status": "pending",
                "total_chunks": 0,
                "indexed_chunks": 0,
                "started_at": time.time(),
                "completed_at": "",
                "error": "",
                "ocr_used": "false",
                "parser_version": "",
            },
        )
    if fields:
        meta_client.hset(key, mapping=fields)


def delete_document_chunks(filename: str) -> int:
    """Remove all vector chunks for a document from Redis."""
    pattern = f"{DOC_PREFIX}{filename}:*"
    deleted = 0
    for key in redis_client.scan_iter(pattern):
        redis_client.delete(key)
        deleted += 1
    return deleted


def count_document_chunks(filename: str) -> int:
    pattern = f"{DOC_PREFIX}{filename}:*"
    return sum(1 for _ in redis_client.scan_iter(pattern))


def file_fingerprint(filepath: str) -> str:
    """SHA-256 of file bytes; used to detect re-uploads and content changes."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def needs_indexing(filepath: str, force: bool = False) -> bool:
    """Return True when a PDF should be parsed and embedded."""
    if force:
        return True
    if not os.path.isfile(filepath):
        return False

    filename = os.path.basename(filepath)
    meta = meta_client.hgetall(indexing_key(filename))
    if not meta:
        return True

    status = meta.get("status", "")
    stored_fp = meta.get("file_fingerprint", "")

    try:
        current_fp = file_fingerprint(filepath)
    except OSError:
        return True

    stored_parser = meta.get("parser_version", "")
    chunk_count = count_document_chunks(filename)
    if (
        status == "complete"
        and stored_fp == current_fp
        and stored_parser == PARSER_VERSION
        and chunk_count > 0
    ):
        return False

    if status == "indexing":
        started_at = float(meta.get("started_at") or 0)
        if time.time() - started_at < INDEXING_STALE_SEC:
            return False
        return True

    if status in {"pending", "failed"}:
        return True

    if status == "complete" and (
        stored_fp != current_fp
        or stored_parser != PARSER_VERSION
        or chunk_count == 0
    ):
        return True

    if status == "skipped" and stored_fp != current_fp:
        return True

    return not meta


def ensure_index():
    """Create the vector index once, if it doesn't already exist."""
    try:
        redis_client.ft(INDEX_NAME).info()
        print(f"Index '{INDEX_NAME}' already exists, skipping creation.")
    except Exception:
        schema = (
            TextField("content"),
            TagField("source"),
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


def parse_value_side(value: str) -> str | None:
    """Extract a meaningful value from the right side of a label=>value row."""
    value = value.strip()
    if not value:
        return None

    # Drop leading form line references (e.g. "9 4,094" or "11a 4,094").
    tokens = value.split()
    while tokens and re.match(r"^\d+[a-z]?\.?$", tokens[0], re.I):
        tokens.pop(0)
    value = " ".join(tokens).strip() or value

    if value in {"0", "0.00", "$0", "$0.00"}:
        return "$0"

    for match in re.finditer(r"\$?[\d,]+\.?\d*", value):
        token = match.group()
        digits = re.sub(r"\D", "", token)
        if "," in token or "." in token or len(digits) >= 3:
            if token.startswith("$"):
                return token
            if "," in token:
                return f"${token}"
            return token

    non_ref = [t for t in tokens if not re.match(r"^\d+[a-z]?\.?$", t, re.I)]
    if non_ref and len(" ".join(non_ref)) >= 2:
        return " ".join(non_ref)
    return None


def _label_is_valid(label: str, parsed_value: str | None) -> bool:
    if not label:
        return False
    if len(label) >= 3:
        return True
    if parsed_value and ("$" in parsed_value or re.search(r"\d", parsed_value)):
        return len(label) >= 2
    return False


def is_junk_value(parsed: str) -> bool:
    """Return True when a parsed value is punctuation, checkbox noise, or empty."""
    stripped = parsed.strip()
    if not stripped:
        return True
    lower = stripped.lower()
    if lower in {"$", "$,", "$,.", ".", ".."}:
        return True
    if re.fullmatch(r"[\.\s,$\-]+", stripped):
        return True
    if re.fullmatch(r"(yes|no)(\s+(yes|no))*", lower):
        return True
    if re.fullmatch(r"(dependent\s*)+", lower):
        return True
    if stripped.count(".") >= max(3, len(stripped) // 2):
        return True
    return False


def is_boilerplate_label(label: str) -> bool:
    """Return True for long instruction headers and generic form chrome."""
    lower = label.lower()
    if len(label) > 120:
        return True
    boilerplate = (
        "see instructions",
        "attach form",
        "check here",
        "do not write",
        "irs use only",
        "if you have a p.o. box",
        "foreign country name",
        "department of the treasury",
        "internal revenue service",
        "u.s. individual",
        "also complete spaces",
        "checking a box below",
    )
    return any(phrase in lower for phrase in boilerplate)


def is_mispaired_row(label: str, parsed: str) -> bool:
    """Return True when the value column looks like another label (layout pairing error)."""
    label_l = label.lower()
    parsed_l = parsed.lower()
    field_phrases = (
        "social security number",
        "last name",
        "first name",
        "middle initial",
        "home address",
        "city, town",
        "spouse's",
        "your social",
    )
    if any(phrase in parsed_l for phrase in field_phrases):
        return True
    if len(parsed_l) > 12 and parsed_l in label_l:
        return True
    if len(label_l) > 12 and label_l in parsed_l:
        return True
    return False


def looks_like_form_instruction_row(label: str, parsed: str) -> bool:
    """Filter dotted leader lines that pair labels with printed reference amounts."""
    if label.count(".") < 8 or len(label) < 40:
        return False
    digits = re.sub(r"\D", "", parsed)
    return len(digits) >= 5


def is_short_numeric_fragment(parsed: str) -> bool:
    digits = re.sub(r"\D", "", parsed)
    return 2 <= len(digits) <= 4 and not parsed.strip().startswith("$")


def is_name_or_address_fragment(label: str, parsed: str) -> bool:
    """Filter mis-paired name/address rows where value is a short number fragment."""
    if not is_short_numeric_fragment(parsed):
        return False
    return len(label.split()) <= 6 and bool(re.search(r"[A-Za-z]", label))


def looks_like_form_reference(label: str, parsed: str) -> bool:
    """Filter rows where the value is a form number, not document-specific data."""
    if not re.fullmatch(r"\d{3,4}", parsed.strip()):
        return False
    lower = label.lower()
    return any(term in lower for term in ("form", "return", "taxable year"))


def is_sensitive_or_noisy_identifier(parsed: str) -> bool:
    """Filter long numeric identifiers (SSN/phone fragments) from summaries."""
    digits = re.sub(r"\D", "", parsed)
    return len(digits) >= 9


def looks_like_garbage_pairing(label: str, parsed: str) -> bool:
    """Filter rows where both sides look like stray form line numbers."""
    if re.match(r"^\d+(\s+\d+)*$", label.strip()) and re.fullmatch(r"\d{2,4}", parsed.strip()):
        return True
    if re.match(r"^\d+\s", label) and re.fullmatch(r"\d{2,4}", parsed.strip()):
        return True
    return False


def looks_like_footer_or_legal_boilerplate(label: str, parsed: str) -> bool:
    """Filter privacy notices, contribution fund line refs, and due-date year rows."""
    lower = label.lower()
    if any(
        term in lower
        for term in (
            "privacy notice",
            "disclosure",
            "paperwork reduction",
            "voluntary tax contribution",
            "intuit.",
        )
    ):
        return True
    if re.search(r"\d{1,2}/\d{1,2}/\d{4}", label) and re.fullmatch(r"\d{4}", parsed.strip()):
        return True
    return False


def looks_like_unrelated_large_amount(label: str, parsed: str) -> bool:
    """Filter large dollar amounts paired with non-financial instruction labels."""
    digits = re.sub(r"\D", "", parsed)
    if len(digits) < 5:
        return False
    lower = label.lower()
    financial_terms = (
        "income", "wage", "tax", "total", "adjusted", "taxable",
        "refund", "owed", "payment", "withheld", "deduction", "mortg",
    )
    if any(term in lower for term in financial_terms):
        return False
    return bool(re.search(r"[\d,]{5,}", parsed))


def field_signal_score(label: str, parsed: str) -> int:
    """Score how useful a label/value pair is for summaries (higher = more signal)."""
    if (
        is_junk_value(parsed)
        or is_boilerplate_label(label)
        or is_mispaired_row(label, parsed)
        or looks_like_form_instruction_row(label, parsed)
        or is_name_or_address_fragment(label, parsed)
        or looks_like_form_reference(label, parsed)
        or is_sensitive_or_noisy_identifier(parsed)
        or looks_like_garbage_pairing(label, parsed)
        or looks_like_footer_or_legal_boilerplate(label, parsed)
        or looks_like_unrelated_large_amount(label, parsed)
    ):
        return 0

    score = 1
    if re.search(r"\$[\d,]+", parsed) or re.search(r"\d{1,3}(?:,\d{3})", parsed):
        score += 8
    elif re.search(r"\d{3,}", parsed):
        score += 5
    elif parsed == "$0":
        score += 4
    elif re.search(r"\d", parsed):
        score += 2

    if len(label) <= 50:
        score += 2
    elif len(label) <= 80:
        score += 1
    elif len(label) > 100:
        score -= 3
    return score


def is_high_signal_field(label: str, parsed: str) -> bool:
    """Return True when a field is worth including in key-field summary blocks."""
    return field_signal_score(label, parsed) >= 4


def format_summary_label(label: str) -> str:
    if len(label) > 80:
        return label[:77] + "..."
    return label


def extract_key_value_rows(page_text: str) -> list[tuple[str, str, int]]:
    """Parse layout rows into (label, parsed_value, signal_score) tuples."""
    rows: list[tuple[str, str, int]] = []
    for row in page_text.split("\n"):
        if "=>" not in row:
            continue
        label, _, value = row.partition("=>")
        label = " ".join(label.split())
        parsed = parse_value_side(value)
        if not parsed or not _label_is_valid(label, parsed):
            continue
        score = field_signal_score(label, parsed)
        if score <= 0:
            continue
        rows.append((label, parsed, score))
    return rows


def extract_key_value_summaries(page_text: str, page_num: int) -> str:
    """Build a generic key-field block from high-signal layout label=>value rows."""
    lines = []
    for label, parsed, _score in extract_key_value_rows(page_text):
        if not is_high_signal_field(label, parsed):
            continue
        lines.append(f"- {format_summary_label(label)}: {parsed}")

    if not lines:
        return ""
    return f"[Key fields — Page {page_num}]\n" + "\n".join(lines)


def rank_document_summary_lines(
    summary_lines: list[str], max_fields: int = DOC_SUMMARY_MAX_FIELDS
) -> list[str]:
    """Keep the highest-signal fields for the document-level summary chunk."""
    scored: list[tuple[int, str]] = []
    for line in summary_lines:
        if not line.startswith("- ") or ": " not in line:
            continue
        body = line[2:]
        label, _, parsed = body.partition(": ")
        score = field_signal_score(label, parsed)
        if score >= 5:
            scored.append((score, line))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [line for _, line in scored[:max_fields]]


def enrich_page_text(page_text: str, page_num: int) -> tuple[str, list[str]]:
    """Prepend key-field summary to page text; return summary lines for doc-level chunk."""
    summary = extract_key_value_summaries(page_text, page_num)
    if not summary:
        return page_text, []
    summary_lines = summary.split("\n")[1:]
    return f"{summary}\n\n{page_text}", summary_lines


def detect_value_column_x(spans: list[tuple[float, float, str]], page_width: float) -> float:
    """Estimate the x-coordinate that separates labels from values."""
    if not spans:
        return page_width * LAYOUT_VALUE_X_RATIO

    xs = sorted({x for _, x, text in spans if text.strip()})
    if len(xs) < 2:
        return page_width * LAYOUT_VALUE_X_RATIO

    best_gap = 0.0
    split_x = page_width * LAYOUT_VALUE_X_RATIO
    for left, right in zip(xs, xs[1:]):
        gap = right - left
        midpoint = (left + right) / 2
        if gap > best_gap and page_width * 0.35 < midpoint < page_width * 0.85:
            best_gap = gap
            split_x = midpoint

    if best_gap >= 20:
        return split_x
    return page_width * LAYOUT_VALUE_X_RATIO


def cluster_spans(spans: list[tuple[float, float, str]]) -> list[dict]:
    """Group spans that share the same visual row."""
    sorted_spans = sorted(spans, key=lambda row: (row[0], row[1]))
    clusters: list[dict] = []
    for y, x, text in sorted_spans:
        if clusters and abs(y - clusters[-1]["y"]) <= LAYOUT_Y_TOLERANCE:
            clusters[-1]["parts"].append((x, text))
            clusters[-1]["y"] = (clusters[-1]["y"] + y) / 2
        else:
            clusters.append({"y": y, "parts": [(x, text)]})
    return clusters


def pair_label_values(spans: list[tuple[float, float, str]], page_width: float) -> str:
    """Pair labels with values from (y, x, text) spans using a shared layout heuristic."""
    if not spans:
        return ""

    value_x = detect_value_column_x(spans, page_width)
    lines_out: list[str] = []
    for cluster in cluster_spans(spans):
        parts = sorted(cluster["parts"], key=lambda part: part[0])
        label = " ".join(text for x, text in parts if x < value_x)
        value = " ".join(text for x, text in parts if x >= value_x)
        if label and value:
            lines_out.append(f"{label} => {value}")
        elif label:
            lines_out.append(label)
        elif value:
            lines_out.append(value)
    return "\n".join(lines_out)


def spans_from_page(page: fitz.Page) -> list[tuple[float, float, str]]:
    """Collect text spans with y/x coordinates from a PDF text layer."""
    spans: list[tuple[float, float, str]] = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                text = span.get("text", "").strip()
                if not text:
                    continue
                spans.append((span["bbox"][1], span["bbox"][0], text))
    return spans


def extract_page_layout(page: fitz.Page) -> str:
    """Pair labels with values using spatial layout (forms, invoices, tables)."""
    spans = spans_from_page(page)
    return pair_label_values(spans, page.rect.width)


def ocr_spans_from_image(pil_image: Image.Image, page_width: float) -> list[tuple[float, float, str]]:
    """Run Tesseract OCR and return spans scaled to PDF page coordinates."""
    scale = page_width / pil_image.width if pil_image.width else 1.0
    data = pytesseract.image_to_data(pil_image, output_type=pytesseract.Output.DICT)
    spans: list[tuple[float, float, str]] = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        if not text:
            continue
        try:
            conf = int(float(data["conf"][i]))
        except (TypeError, ValueError):
            conf = -1
        if conf < OCR_MIN_CONFIDENCE:
            continue
        x = float(data["left"][i]) * scale
        y = float(data["top"][i]) * scale
        spans.append((y, x, text))
    return spans


def ocr_page_layout(filepath: str, page_index: int) -> str:
    """Render a PDF page and run bbox-aware OCR layout pairing."""
    doc = fitz.open(filepath)
    try:
        page = doc[page_index]
        matrix = fitz.Matrix(OCR_RENDER_DPI / 72, OCR_RENDER_DPI / 72)
        pixmap = page.get_pixmap(matrix=matrix)
        pil_image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        spans = ocr_spans_from_image(pil_image, page.rect.width)
        return pair_label_values(spans, page.rect.width).strip()
    finally:
        doc.close()


def layout_has_pairs(text: str) -> bool:
    """Return True when text contains label=>value rows with parseable values."""
    for row in text.split("\n"):
        if "=>" not in row:
            continue
        _, _, value = row.partition("=>")
        if parse_value_side(value):
            return True
    return False


def merge_layout_and_ocr(layout_text: str, ocr_text: str) -> str:
    """Keep structured layout rows; append OCR-only content without => pairs."""
    layout_lines = [line for line in layout_text.split("\n") if line.strip()]
    ocr_lines = [line for line in ocr_text.split("\n") if line.strip()]
    layout_set = set(layout_lines)
    extras = [line for line in ocr_lines if line not in layout_set and "=>" not in line]
    if not extras:
        return layout_text
    return layout_text + "\n" + "\n".join(extras)


def page_has_values(text: str) -> bool:
    """Return True when a page contains paired label=>value rows or dollar amounts."""
    if "=>" in text and re.search(r"\d", text.split("=>", 1)[-1]):
        return True
    return bool(re.search(r"\$[\d,]+|\b\d{1,3}(?:,\d{3})+\.?\d*\b", text))


def extract_pdf_pages(filepath: str) -> tuple[list[str], bool]:
    """Extract text page-by-page with layout-aware pairing; OCR when a page is sparse."""
    doc = fitz.open(filepath)
    page_texts = []
    ocr_used = False

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            layout_text = extract_page_layout(page).strip()

            if layout_has_pairs(layout_text):
                text = layout_text
            elif len(layout_text) < MIN_PAGE_TEXT_CHARS:
                text = ocr_page_layout(filepath, page_index)
                ocr_used = True
            elif not page_has_values(layout_text):
                ocr_text = ocr_page_layout(filepath, page_index)
                ocr_used = True
                if layout_has_pairs(ocr_text):
                    text = ocr_text if not layout_text else merge_layout_and_ocr(layout_text, ocr_text)
                elif layout_text and layout_has_pairs(layout_text):
                    text = layout_text
                else:
                    text = ocr_text or layout_text
            else:
                text = layout_text

            page_texts.append(text.strip())
    finally:
        doc.close()

    return page_texts, ocr_used


def chunk_pages(page_texts: list[str], max_chars: int = CHUNK_MAX_CHARS) -> list[str]:
    """Chunk by page so form fields stay together; split oversized pages by line."""
    chunks = []
    for page_index, page_text in enumerate(page_texts, start=1):
        page_text = page_text.strip()
        if not page_text:
            continue

        header = f"--- Page {page_index} ---\n"
        if len(header) + len(page_text) <= max_chars:
            chunks.append(header + page_text)
            continue

        current = header
        for line in page_text.split("\n"):
            candidate = current + line + "\n"
            if len(candidate) > max_chars and len(current) > len(header):
                chunks.append(current.strip())
                current = header + line + "\n"
            else:
                current = candidate
        if current.strip():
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


def index_pdf(filepath: str, force: bool = False):
    """Read a PDF, chunk it, embed each chunk, and store it in Redis."""
    filename = os.path.basename(filepath)
    if not needs_indexing(filepath, force=force):
        print(f"Skipping {filename} (already indexed).")
        return

    print(f"Indexing {filename}...")

    try:
        content_fp = file_fingerprint(filepath)
        existing = meta_client.hgetall(indexing_key(filename))
        started_at = existing.get("started_at") or time.time()
        set_indexing_status(
            filename,
            status="indexing",
            started_at=started_at,
            total_chunks=0,
            indexed_chunks=0,
            completed_at="",
            error="",
            ocr_used="false",
        )

        delete_document_chunks(filename)

        page_texts, ocr_used = extract_pdf_pages(filepath)

        enriched_pages = []
        doc_summary_lines = []
        for page_num, page_text in enumerate(page_texts, start=1):
            enriched, summary_lines = enrich_page_text(page_text, page_num)
            enriched_pages.append(enriched)
            doc_summary_lines.extend(summary_lines)

        chunks = chunk_pages(enriched_pages)
        ranked_summary = rank_document_summary_lines(doc_summary_lines)
        if len(ranked_summary) >= DOC_SUMMARY_MIN_FIELDS:
            doc_summary = "[Key fields — document summary]\n" + "\n".join(ranked_summary)
            chunks.insert(0, doc_summary)

        if not chunks:
            print(f"No extractable text found in {filename}, skipping.")
            set_indexing_status(
                filename,
                status="skipped",
                total_chunks=0,
                indexed_chunks=0,
                completed_at=time.time(),
                error="No extractable text found in PDF.",
                ocr_used=str(ocr_used).lower(),
                file_fingerprint=content_fp,
            )
            return

        set_indexing_status(
            filename,
            total_chunks=len(chunks),
            indexed_chunks=0,
            ocr_used=str(ocr_used).lower(),
        )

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
            set_indexing_status(filename, indexed_chunks=i + 1)

        set_indexing_status(
            filename,
            status="complete",
            completed_at=time.time(),
            file_fingerprint=content_fp,
            parser_version=PARSER_VERSION,
        )
        ocr_note = " (OCR)" if ocr_used else ""
        print(f"Indexed {filename} as {len(chunks)} chunk(s){ocr_note}.")

    except Exception as exc:
        print(f"Failed to index {filename}: {exc}")
        set_indexing_status(
            filename,
            status="failed",
            completed_at=time.time(),
            error=str(exc),
        )


class PDFHandler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory and event.src_path.lower().endswith(".pdf"):
            # Give the file a moment to finish writing to disk before reading it
            time.sleep(1)
            index_pdf(event.src_path)

    def on_modified(self, event):
        if not event.is_directory and event.src_path.lower().endswith(".pdf"):
            time.sleep(1)
            if needs_indexing(event.src_path):
                index_pdf(event.src_path)


def index_existing_files():
    """Index PDFs that are new, changed, outdated parser, or missing chunks."""
    for filename in os.listdir(WATCH_FOLDER):
        if filename.lower().endswith(".pdf"):
            filepath = os.path.join(WATCH_FOLDER, filename)
            meta = meta_client.hgetall(indexing_key(filename))
            if meta.get("parser_version", "") != PARSER_VERSION:
                print(f"Re-indexing {filename} (parser v{meta.get('parser_version', '?')} -> {PARSER_VERSION}).")
                index_pdf(filepath, force=True)
            elif needs_indexing(filepath):
                index_pdf(filepath)
            else:
                print(f"Skipping {filename} (already indexed).")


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

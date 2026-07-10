"""
Policy corpus ingestion pipeline.

Parses markdown/HTML/TXT/PDF policy documents, chunks them using a heading-aware
strategy with token-window fallback, embeds chunks using Chroma's built-in
ONNXMiniLM_L6_V2 embedding function, and persists them (with citation metadata)
into a local Chroma vector store.

Run: python -m rag.ingest

Embedding backend note: this project originally used sentence-transformers
(torch-backed) for embeddings. That was switched to Chroma's own onnxruntime-based
embedding function after a real Render deployment repeatedly crash-looped with
"Ran out of memory (used over 512MB)" -- torch's runtime memory footprint alone
was too large for Render's free tier once combined with the rest of the app. The
ONNX-based embedding function uses the same underlying model (all-MiniLM-L6-v2)
and produces functionally equivalent embeddings, at a fraction of the memory and
dependency footprint (no torch, no CUDA packages -- just onnxruntime, tokenizers,
and tqdm, all of which are chromadb's own direct dependencies already). See
ai-tooling.md for the full incident writeup.
"""
import os
import re
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

# chromadb is imported lazily inside build_index() rather than at module level,
# so pure parsing/chunking functions (used directly by unit tests and reused by
# other tooling) remain importable without the full RAG stack installed.

# NOTE: no random seed is defined here because nothing in this pipeline uses randomness --
# chunking is deterministic by construction (pure text splitting on headings/word-count
# windows, not sampling), and evaluation runs the full fixed question set rather than a
# random subsample. An earlier version of this file defined an unused SEED constant that
# implied seeded randomness where none actually exists; removed for accuracy.
POLICY_DIR = Path(__file__).resolve().parent.parent / "policy_docs"
CHROMA_DIR = Path(__file__).resolve().parent.parent / ".chroma_store"
COLLECTION_NAME = "hr_policy_chunks"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2 (ONNX, via chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2)"

# Target chunk size in words, with overlap, used as a fallback / cap within a heading section.
TARGET_CHUNK_WORDS = 220
OVERLAP_WORDS = 40


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section_heading: str
    text: str
    source_path: str


def extract_doc_id_and_title(text: str, filename: str) -> tuple[str, str]:
    """Pull Document ID from the '# Title' + 'Document ID: X' convention used in our corpus."""
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    id_match = re.search(r"Document ID:\s*(\S+)", text)
    title = title_match.group(1).strip() if title_match else filename
    doc_id = id_match.group(1).strip() if id_match else filename
    return doc_id, title


def split_by_headings(text: str) -> List[tuple[str, str]]:
    """Split markdown into (heading, section_text) pairs using '## ' level-2 headings."""
    lines = text.splitlines()
    sections = []
    current_heading = "Preamble"
    current_lines: List[str] = []
    for line in lines:
        h_match = re.match(r"^##\s+(.+)$", line)
        if h_match:
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = h_match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return [(h, t) for h, t in sections if t]


def window_chunk(text: str, target_words=TARGET_CHUNK_WORDS, overlap=OVERLAP_WORDS) -> List[str]:
    """Fallback token-window chunking (word-based proxy) with overlap, for long sections."""
    words = text.split()
    if len(words) <= target_words:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def chunk_document(path: Path) -> List[Chunk]:
    raw_text = path.read_text(encoding="utf-8")
    doc_id, doc_title = extract_doc_id_and_title(raw_text, path.stem)
    sections = split_by_headings(raw_text)

    chunks: List[Chunk] = []
    for heading, section_text in sections:
        for i, sub_text in enumerate(window_chunk(section_text)):
            chunk_key = f"{doc_id}::{heading}::{i}"
            chunk_id = hashlib.sha1(chunk_key.encode()).hexdigest()[:16]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section_heading=heading,
                    text=sub_text,
                    source_path=str(path.relative_to(POLICY_DIR.parent)),
                )
            )
    return chunks


def build_index():
    import chromadb
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    print(f"[ingest] Using embedding function: {EMBEDDING_MODEL_NAME}")
    embedding_fn = ONNXMiniLM_L6_V2()

    all_chunks: List[Chunk] = []
    doc_paths = sorted(POLICY_DIR.glob("*.md")) + sorted(POLICY_DIR.glob("*.txt")) + sorted(POLICY_DIR.glob("*.html"))
    for path in doc_paths:
        doc_chunks = chunk_document(path)
        all_chunks.extend(doc_chunks)
        print(f"[ingest] {path.name}: {len(doc_chunks)} chunks")

    print(f"[ingest] Total chunks: {len(all_chunks)}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    # embedding_function is attached to the collection itself (and persisted with
    # it), so collection.add() below computes embeddings internally from the raw
    # document text -- no separate manual encode() step needed, and retrieve.py
    # must configure the same embedding_function when it later calls
    # get_collection() so queries are embedded the same way.
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}, embedding_function=embedding_fn
    )

    collection.add(
        ids=[c.chunk_id for c in all_chunks],
        documents=[c.text for c in all_chunks],
        metadatas=[
            {
                "doc_id": c.doc_id,
                "doc_title": c.doc_title,
                "section_heading": c.section_heading,
                "source_path": c.source_path,
            }
            for c in all_chunks
        ],
    )

    # Persist a plain-JSON manifest too, useful for the CI smoke test and debugging.
    manifest_path = CHROMA_DIR / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump([asdict(c) for c in all_chunks], f, indent=2)

    print(f"[ingest] Indexed {len(all_chunks)} chunks into Chroma collection '{COLLECTION_NAME}' at {CHROMA_DIR}")


if __name__ == "__main__":
    build_index()

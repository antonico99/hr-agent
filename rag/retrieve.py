"""
RAG retrieval layer. Loads the persisted Chroma collection (with its attached
ONNX embedding function) once, then exposes a search() function used both by
the MCP search_policy_documents tool and by direct debugging/eval scripts.

Embedding backend note: see rag/ingest.py's module docstring for why this uses
Chroma's built-in ONNXMiniLM_L6_V2 embedding function (onnxruntime-based)
instead of sentence-transformers (torch-based) -- in short, torch's memory
footprint was too large for Render's free tier and caused repeated OOM crashes
in a real deployment.

IMPORTANT -- stdout protection: this module is called from inside an MCP server
that communicates with its client over stdio (structured JSON-RPC messages on
stdout, one per line). If any imported library prints anything to stdout -- a
warning, a progress bar, a telemetry notice -- during import or first use, it
corrupts that protocol stream. All heavy-library imports and queries below are
wrapped in _suppress_stdout() as a defensive measure against this whole class
of bug, regardless of which specific library is responsible.
"""
import os
import sys
from pathlib import Path
from typing import List, Optional
from functools import lru_cache
from contextlib import contextmanager

CHROMA_DIR = Path(__file__).resolve().parent.parent / ".chroma_store"
COLLECTION_NAME = "hr_policy_chunks"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2 (ONNX, via chromadb.utils.embedding_functions.ONNXMiniLM_L6_V2)"


class RagUnavailableError(RuntimeError):
    """Raised when the RAG stack (chromadb / embedding function / built index) isn't ready."""


@contextmanager
def _suppress_stdout():
    """Temporarily redirect stdout to devnull. See module docstring for why this
    matters specifically for this MCP-stdio-server codepath."""
    old_stdout = sys.stdout
    devnull = open(os.devnull, "w")
    try:
        sys.stdout = devnull
        yield
    finally:
        sys.stdout = old_stdout
        devnull.close()


# NOTE: chromadb is imported lazily, inside the functions below, rather than at
# module load time. This means the MCP server process can still start up and
# serve the non-RAG tools (employee/PTO/benefits lookups, ticket creation) even
# in an environment where the RAG stack isn't installed yet or the index hasn't
# been built -- the RAG-dependent tools simply return a clear error instead of
# crashing the whole server. This matches the "handle failures gracefully"
# requirement for unavailable tools/incomplete evidence.

@lru_cache(maxsize=1)
def _get_collection():
    with _suppress_stdout():
        try:
            import chromadb
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        except ImportError as e:
            raise RagUnavailableError(
                "chromadb is not installed. Run `pip install -r requirements.txt`."
            ) from e
        if not CHROMA_DIR.exists():
            raise RagUnavailableError(
                "Policy index not found. Run `python -m rag.ingest` to build the vector store first."
            )
        try:
            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            # Must pass the same embedding_function used at index-build time
            # (rag/ingest.py) so query text is embedded consistently with how the
            # stored documents were embedded.
            return client.get_collection(COLLECTION_NAME, embedding_function=ONNXMiniLM_L6_V2())
        except Exception as e:
            raise RagUnavailableError(
                f"Failed to open the policy index ({e}). Run `python -m rag.ingest` "
                "first if it hasn't been built yet."
            ) from e


def search_policy_documents(query: str, top_k: int = 5, doc_id_filter: Optional[str] = None) -> List[dict]:
    """
    Top-k semantic search over the policy corpus.
    Returns a list of dicts: {doc_id, doc_title, section_heading, snippet, score, source_path}
    """
    collection = _get_collection()

    with _suppress_stdout():
        where = {"doc_id": doc_id_filter} if doc_id_filter else None
        try:
            # query_texts (not query_embeddings): the collection's attached embedding
            # function handles embedding the query text internally, consistent with
            # how documents were embedded at index-build time. Note: the embedding
            # function's underlying ONNX model is itself downloaded lazily, on first
            # real use -- i.e. HERE, not when _get_collection() merely opens the
            # collection -- so a download failure at this point must be caught here
            # too, not just around collection-open, or it surfaces as a raw
            # unhandled exception instead of the intended graceful RagUnavailableError.
            results = collection.query(
                query_texts=[query],
                n_results=top_k,
                where=where,
            )
        except Exception as e:
            raise RagUnavailableError(f"Policy search query failed ({e}).") from e

    hits = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        hits.append({
            "doc_id": meta["doc_id"],
            "doc_title": meta["doc_title"],
            "section_heading": meta["section_heading"],
            "snippet": results["documents"][0][i][:500],
            "score": round(1 - distance, 4),  # cosine similarity proxy
            "source_path": meta["source_path"],
        })
    return hits


def get_policy_section(doc_id: str, section_heading: str) -> Optional[dict]:
    """Fetch a specific section of a specific document by exact doc_id + heading match."""
    collection = _get_collection()
    with _suppress_stdout():
        results = collection.get(where={"$and": [{"doc_id": doc_id}, {"section_heading": section_heading}]})
    if not results["ids"]:
        return None
    return {
        "doc_id": doc_id,
        "section_heading": section_heading,
        "doc_title": results["metadatas"][0]["doc_title"],
        "text": "\n\n".join(results["documents"]),
        "source_path": results["metadatas"][0]["source_path"],
    }

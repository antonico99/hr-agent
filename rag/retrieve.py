"""
RAG retrieval layer. Loads the persisted Chroma collection and the local
embedding model once, then exposes a search() function used both by the
MCP search_policy_documents tool and by direct debugging/eval scripts.

IMPORTANT -- stdout protection: this module is called from inside an MCP server
that communicates with its client over stdio (structured JSON-RPC messages on
stdout, one per line). If any imported library (torch, sentence-transformers,
chromadb, huggingface_hub, tqdm, etc.) prints anything to stdout -- a warning, a
progress bar, a telemetry notice -- during import or first use, it corrupts that
protocol stream. The client then waits forever for a well-formed JSON response
that will never arrive, which is indistinguishable from a hang. This was observed
directly in practice: plain JSON-lookup tools always responded instantly, but the
very first call to a RAG-backed tool in a freshly-started MCP subprocess would
hang indefinitely with no error. All heavy-library imports, model loading, and
queries below are wrapped in _suppress_stdout() as a defensive measure against
this whole class of bug, regardless of which specific library is responsible.
"""
import os
import sys
from pathlib import Path
from typing import List, Optional
from functools import lru_cache
from contextlib import contextmanager

CHROMA_DIR = Path(__file__).resolve().parent.parent / ".chroma_store"
COLLECTION_NAME = "hr_policy_chunks"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RagUnavailableError(RuntimeError):
    """Raised when the RAG stack (chromadb / sentence-transformers / built index) isn't ready."""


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


# NOTE: chromadb and sentence-transformers are imported lazily, inside the functions
# below, rather than at module load time. This means the MCP server process can still
# start up and serve the non-RAG tools (employee/PTO/benefits lookups, ticket creation)
# even in an environment where the RAG stack isn't installed yet or the index hasn't
# been built -- the RAG-dependent tools simply return a clear error instead of crashing
# the whole server. This matches the "handle failures gracefully" requirement for
# unavailable tools/incomplete evidence.

@lru_cache(maxsize=1)
def _get_model():
    # By the time this runs, `python -m rag.ingest` has already downloaded and cached
    # the embedding model locally. Without forcing offline mode, sentence-transformers
    # / huggingface_hub still makes a "check for updates" network call to
    # huggingface.co on every load, even when the cache is already present and valid.
    # On slow, restrictive, or proxied networks that call can hang or time out for a
    # long time before silently falling back to the local cache. Since we never need
    # a newer model version at runtime, we skip that network round-trip entirely.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    with _suppress_stdout():
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RagUnavailableError(
                "sentence-transformers is not installed. Run `pip install -r requirements.txt`."
            ) from e
        try:
            return SentenceTransformer(EMBEDDING_MODEL_NAME)
        except Exception as e:
            raise RagUnavailableError(
                f"Failed to load the embedding model in offline mode ({e}). Run "
                "`python -m rag.ingest` first to download and cache it."
            ) from e


@lru_cache(maxsize=1)
def _get_collection():
    with _suppress_stdout():
        try:
            import chromadb
        except ImportError as e:
            raise RagUnavailableError(
                "chromadb is not installed. Run `pip install -r requirements.txt`."
            ) from e
        if not CHROMA_DIR.exists():
            raise RagUnavailableError(
                "Policy index not found. Run `python -m rag.ingest` to build the vector store first."
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return client.get_collection(COLLECTION_NAME)


def search_policy_documents(query: str, top_k: int = 5, doc_id_filter: Optional[str] = None) -> List[dict]:
    """
    Top-k semantic search over the policy corpus.
    Returns a list of dicts: {doc_id, doc_title, section_heading, snippet, score, source_path}
    """
    model = _get_model()
    collection = _get_collection()

    with _suppress_stdout():
        query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()

        where = {"doc_id": doc_id_filter} if doc_id_filter else None
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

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

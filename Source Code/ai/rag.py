"""Local semantic search. Only the ingestion command builds collections."""
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "instance" / "copilot"
FIELDS = ("Project Size", "App Type", "Team Experience", "Technology", "Complexity")


def describe(project):
    return "; ".join(f"{key}: {project[key]}" for key in FIELDS)


@lru_cache
def client():
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(INDEX), settings=Settings(anonymized_telemetry=False)
    )


def search_similar_projects(project):
    if not (INDEX / "chroma.sqlite3").exists():
        raise FileNotFoundError("Run python -m ai.ingest first")
    collection = client().get_collection("projects", embedding_function=None)
    result = collection.query(
        query_embeddings=embed([describe(project)]),
        n_results=3, include=["metadatas"],
    )
    return [
        {"id": key, **row}
        for key, row in zip(result["ids"][0], result["metadatas"][0])
    ]


@lru_cache
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(ROOT / "instance" / "all-MiniLM-L6-v2"), local_files_only=True, device="cpu"
    )


def embed(texts):
    return encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False)

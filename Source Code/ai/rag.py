"""Read-only retrieval. No model downloads during web requests."""
import csv
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
MODE = os.getenv("RETRIEVAL_MODE", "local").strip().lower()
INDEX = ROOT / "instance" / ("copilot" if MODE == "minilm" else "copilot-local")
FIELDS = ("Project Size", "App Type", "Team Experience", "Technology", "Complexity")


def describe(project):
    return "; ".join(f"{key}: {project[key]}" for key in FIELDS)


@lru_cache
def client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(INDEX), settings=Settings(anonymized_telemetry=False))


@lru_cache
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(ROOT / "instance" / "all-MiniLM-L6-v2"),
                               local_files_only=True, device="cpu")


def embed(texts):
    if MODE == "minilm":
        return encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    # Fixed vocabulary hashing needs no network, fitted state or model download.
    from sklearn.feature_extraction.text import HashingVectorizer
    return HashingVectorizer(n_features=4096, alternate_sign=False, stop_words="english",
                             dtype=float).transform(texts).toarray()


def rows():
    with (ROOT / "Dataset Software Effort.csv").open(encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def search_similar_projects(project):
    candidates = []
    if (INDEX / "chroma.sqlite3").exists():
        try:
            collection = client().get_collection("projects", embedding_function=None)
            result = collection.query(query_embeddings=embed([describe(project)]),
                                      n_results=min(60, collection.count()), include=["metadatas"])
            candidates = list(zip(result["ids"][0], result["metadatas"][0]))
        except Exception:
            # Keep numeric and categorical matching available if Chroma is offline.
            candidates = []
    if not candidates:
        candidates = [(f"project-{i}", row) for i, row in enumerate(rows(), 1)]

    def distance(pair):
        row = pair[1]
        mismatch = sum(row[key] != project[key] for key in FIELDS[1:])
        return mismatch + abs(int(row["Project Size"]) - int(project["Project Size"])) / 250

    return [{"id": key, **row} for key, row in sorted(candidates, key=distance)[:3]]


def search_notes(question):
    if not (INDEX / "chroma.sqlite3").exists():
        return []
    notes = client().get_collection("notes", embedding_function=None)
    if not notes.count():
        return []
    result = notes.query(query_embeddings=embed([question]), n_results=min(3, notes.count()),
                         include=["documents", "metadatas", "distances"])
    matches = []
    for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0]):
        if distance < (0.67 if MODE == "minilm" else 0.91):
            matches.append({"source": meta["source"], "page": meta.get("page", 1), "text": text})
    return matches

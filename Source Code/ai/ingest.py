"""Run from Source Code with python -m ai.ingest [notes.txt notes.pdf ...]."""
import csv
import sys
from pathlib import Path

from .rag import ROOT, client, describe, embed


def note_text(path):
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    raise ValueError(f"Unsupported note: {path}")


def index(name, entries):
    collection = client().get_or_create_collection(
        name, embedding_function=None, metadata={"hnsw:space": "cosine"}
    )
    ids = []
    for start in range(0, len(entries), 128):
        batch = entries[start:start + 128]
        keys, texts, rows = zip(*batch)
        collection.upsert(ids=list(keys), documents=list(texts),
                          metadatas=list(rows), embeddings=embed(list(texts)))
        ids.extend(keys)
    stale = set(collection.get(include=[])["ids"]) - set(ids)
    if stale:
        collection.delete(ids=list(stale))
    print(f"Indexed {collection.count()} {name}")


def main(notes):
    model = ROOT / "instance" / "all-MiniLM-L6-v2"
    if not model.exists():
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").save(str(model))

    with (ROOT / "Dataset Software Effort.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    index("projects", [(f"project-{i}", describe(row), row)
                       for i, row in enumerate(rows, 1)])
    # Keep notes separate so they cannot displace any of the three projects.
    if notes:
        chunks = []
        for number, path in enumerate(notes):
            text = note_text(path)
            for offset in range(0, len(text), 600):
                chunk = text[offset:offset + 700].strip()
                if chunk:
                    chunks.append((f"{number}-{offset}", chunk, {"source": path.name}))
        index("notes", chunks)


if __name__ == "__main__":
    main([Path(arg) for arg in sys.argv[1:]])

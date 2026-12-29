"""Run from Source Code with python -m ai.ingest [notes.txt notes.pdf ...]."""

import sys
from pathlib import Path

from .rag import ROOT, MODE, client, describe, embed, rows


def pages(path):
    if path.suffix.lower() in (".txt", ".md"):
        yield path.read_text(encoding="utf-8")
    elif path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        for page in PdfReader(path).pages:
            yield page.extract_text() or ""
    else:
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
    if MODE == "minilm" and not model.exists():
        from sentence_transformers import SentenceTransformer
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").save(str(model))

    index("projects", [(f"project-{i}", describe(row), row)
                       for i, row in enumerate(rows(), 1)])
    # Only explicitly supplied, shared documents are searchable by all signed-in users.
    if notes:
        chunks = []
        for number, path in enumerate(notes):
            for page, text in enumerate(pages(path), 1):
                words = text.split()
                for start in range(0, len(words), 110):
                    chunk = " ".join(words[start:start + 135])
                    meta = {"source": path.name, "page": page}
                    chunks.append((f"{number}-{page}-{start}", chunk, meta))
                    if start + 135 >= len(words):
                        break
        if not chunks:
            raise ValueError("No readable text. Check the document text layer.")
        index("notes", chunks)


if __name__ == "__main__":
    main([Path(arg) for arg in sys.argv[1:]])

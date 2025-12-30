import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = "data/processed/chunks.jsonl"
INDEX_PATH = "vectorstore/faiss_index"

os.makedirs(INDEX_PATH, exist_ok=True)

# Lightweight + CPU-friendly embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

texts = []

with open(CHUNKS_PATH, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if not line.strip():
            continue
        record = json.loads(line)
        texts.append(record["text"])

print(f"Loaded {len(texts)} chunks")

# Create embeddings
embeddings = embedder.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=False
).astype("float32")

# Build FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, os.path.join(INDEX_PATH, "index.faiss"))

# Save text mapping
with open(
    os.path.join(INDEX_PATH, "texts.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(texts, f, ensure_ascii=False)

print("FAISS index built and saved")

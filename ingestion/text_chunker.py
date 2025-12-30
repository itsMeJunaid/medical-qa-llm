import os
import json

input_txt = "data/processed/pdf_txt"
output_chunks = "data/processed/chunks.jsonl"

os.makedirs(os.path.dirname(output_chunks), exist_ok=True)

with open(output_chunks, "w", encoding="utf-8") as out:
    for fname in os.listdir(input_txt):
        if not fname.lower().endswith(".txt"):
            continue

        path = os.path.join(input_txt, fname)

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

        # Simple chunking — adjust size later for your LLM
        chunk_size = 500  # characters per chunk

        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size].strip()
            if chunk:
                record = {
                    "text": chunk,
                    "source": fname
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"Chunked: {fname}")
print("Text chunking completed.")
import json
import faiss
import numpy as np
import torch
import time
import logging
from sentence_transformers import SentenceTransformer
from utils.device_manager import device_manager

logger = logging.getLogger(__name__)

INDEX_DIR = "vectorstore/faiss_index"

# Initialize embedder on GPU if available
device = device_manager.get_device()
device_type = device_manager.get_device_type()

logger.info(f"📦 Loading embedder on {device_type}...")
embedder = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=device  # Use GPU/CPU based on availability
)

logger.info("📚 Loading FAISS index...")
index = faiss.read_index(f"{INDEX_DIR}/index.faiss")

# GPU acceleration for FAISS (optional - CPU fallback works fine)
if device == "cuda":
    try:
        logger.info("⚡ Attempting to transfer FAISS index to GPU...")
        # Check if GPU support is available in faiss
        if hasattr(faiss, 'StandardGpuResources'):
            gpu_resource = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(gpu_resource, 0, index)
            logger.info("✅ Index transferred to GPU successfully")
        else:
            logger.info("ℹ️  FAISS GPU support not available. Using CPU for search.")
    except Exception as e:
        logger.info(f"ℹ️  GPU index transfer skipped: {type(e).__name__}. Using CPU search (still fast).")

with open(f"{INDEX_DIR}/texts.json", "r", encoding="utf-8") as f:
    texts = json.load(f)

def retrieve_context(query: str, k: int = 1):
    """Retrieve context with GPU optimization"""
    retrieval_start = time.time()
    
    # Encode query on GPU if available
    query_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    
    # Search (optimized on GPU if available)
    _, indices = index.search(query_vec, k)
    
    retrieval_time = time.time() - retrieval_start
    logger.debug(f"🔍 Context retrieval in {retrieval_time:.3f}s ({device_type})")
    
    return [texts[i] for i in indices[0]]

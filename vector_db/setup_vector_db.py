# =============================================
# setup_vector_db.py
# Vector Database Initialization for MemoryAgent
# GPU-Compatible Version (FAISS + RTX)
# =============================================

import os
import json
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# ------------------------------------------------
# Configuration
# ------------------------------------------------
VECTOR_DB_PATH = os.path.join("vector_db", "faiss_index")
META_PATH = os.path.join("vector_db", "metadata.json")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small, accurate, GPU-friendly

# ------------------------------------------------
# Initialize folders
# ------------------------------------------------
os.makedirs(VECTOR_DB_PATH, exist_ok=True)

# ------------------------------------------------
# Load embedding model
# ------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔍 Loading embedding model on {device.upper()} ...")
model = SentenceTransformer(EMBEDDING_MODEL, device=device)

# ------------------------------------------------
# Create FAISS index (GPU if available)
# ------------------------------------------------
embedding_dim = model.get_sentence_embedding_dimension()
cpu_index = faiss.IndexFlatL2(embedding_dim)

if torch.cuda.is_available():
    print("⚙️  Moving FAISS index to GPU...")
    res = faiss.StandardGpuResources()
    gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index)
    index = gpu_index
else:
    print("⚙️  Using CPU FAISS index.")
    index = cpu_index

# ------------------------------------------------
# Save the empty FAISS index
# ------------------------------------------------
faiss.write_index(faiss.index_gpu_to_cpu(index), os.path.join(VECTOR_DB_PATH, "memory.index"))

# ------------------------------------------------
# Create metadata file
# ------------------------------------------------
metadata = {
    "model_name": EMBEDDING_MODEL,
    "embedding_dim": embedding_dim,
    "entries": 0,
    "device": device,
    "description": "FAISS vector memory for geothermal AI assistant (GPU compatible)"
}

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"✅ Vector DB initialized at: {VECTOR_DB_PATH}")
print(f"🧠 Metadata saved to: {META_PATH}")
import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class MemoryAgent:
    """
    Lightweight FAISS-based memory for storing and retrieving conversation or analysis context.
    Works on Windows (CPU FAISS) but still uses GPU for embeddings if available.
    """
    def __init__(self, index_path="vector_db/faiss_index/memory.index", meta_path="vector_db/metadata.json"):
        self.index_path = index_path
        self.meta_path = meta_path

        # Load embedding model (uses GPU if available)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.model = self.model.to("cuda" if self.model.device.type == "cuda" else "cpu")

        # FAISS index for 384-dim embeddings
        self.index = faiss.IndexFlatL2(384)
        self.memory = []
        self.load()

    # ------------------- Internal utils -------------------
    def embed(self, text):
        emb = self.model.encode([text], normalize_embeddings=True)
        return np.array(emb, dtype="float32")

    # ------------------- Add & Save -------------------
    def add_entry(self, text, meta=None):
        emb = self.embed(text)
        self.index.add(emb)
        self.memory.append({"text": text, "meta": meta or {}})
        self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.meta_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, indent=2)

    # ------------------- Load -------------------
    def load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.memory = json.load(f)
            print(f" MemoryAgent loaded {len(self.memory)} entries from disk")
        else:
            print(" New MemoryAgent instance initialized")

    # ------------------- Query -------------------
    def search(self, query, k=3):
        if not self.memory:
            return []
        q_emb = self.embed(query)
        D, I = self.index.search(q_emb, k)
        results = []
        for i in I[0]:
            if i < len(self.memory):
                results.append(self.memory[i])
        return results


# ------------------- Demo -------------------
if __name__ == "__main__":
    mem = MemoryAgent()
    mem.add_entry("Predicted average temperature for Site A was 78 °C.")
    mem.add_entry("Optimization result favored Site C due to higher permeability.")
    res = mem.search("Which site had best performance?")
    print(res)
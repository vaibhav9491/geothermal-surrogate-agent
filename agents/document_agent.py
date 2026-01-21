# agents/document_agent.py
import os
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class DocumentAgent:
    """Offline document agent: allows local Q&A over PDF files without OpenAI API."""
    def __init__(self, vector_db_path="vector_db/faiss_index", model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.vector_db_path = vector_db_path
        self.index = None
        self.text_chunks = []
        self.load_or_init_index()

    def load_or_init_index(self):
        os.makedirs(self.vector_db_path, exist_ok=True)
        index_file = os.path.join(self.vector_db_path, "doc_index.faiss")
        txt_file = os.path.join(self.vector_db_path, "doc_texts.txt")
        if os.path.exists(index_file) and os.path.exists(txt_file):
            self.index = faiss.read_index(index_file)
            with open(txt_file, "r", encoding="utf-8") as f:
                self.text_chunks = f.read().splitlines()
            print(f"📚 Loaded {len(self.text_chunks)} PDF text chunks from disk.")
        else:
            dim = self.model.get_sentence_embedding_dimension()
            self.index = faiss.IndexFlatL2(dim)
            print("🧠 Initialized new empty FAISS index for documents.")

    def save_index(self):
        faiss.write_index(self.index, os.path.join(self.vector_db_path, "doc_index.faiss"))
        with open(os.path.join(self.vector_db_path, "doc_texts.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.text_chunks))

    def load_pdf(self, pdf_path):
        """Extract text from PDF file."""
        text = ""
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() + "\n"
        chunks = [text[i:i + 800] for i in range(0, len(text), 800)]
        self.text_chunks.extend(chunks)
        embeddings = self.model.encode(chunks, show_progress_bar=False)
        self.index.add(np.array(embeddings).astype("float32"))
        self.save_index()
        print(f"✅ Added {len(chunks)} chunks from {os.path.basename(pdf_path)} to FAISS index.")

    def query(self, question, top_k=3):
        """Retrieve similar context for a question."""
        if self.index.ntotal == 0:
            return "No documents available. Please load a PDF first."

        q_emb = self.model.encode([question]).astype("float32")
        D, I = self.index.search(q_emb, top_k)
        results = [self.text_chunks[i] for i in I[0] if i < len(self.text_chunks)]
        response = "\n---\n".join(results)
        return f"📖 **Most Relevant Passages:**\n\n{response}"
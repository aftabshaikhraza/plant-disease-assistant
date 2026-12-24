"""
Same embed -> store -> search pattern as before: chunk the disease info,
embed with sentence-transformers, store in Chroma, retrieve by similarity.
"""
from dataclasses import dataclass
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedChunk:
    text: str
    score: float


class DiseaseRetriever:
    def __init__(self, persist_dir: str = "./data/chroma", embedding_model: str = "all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(embedding_model, device="cpu")
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection("disease_info")
        if self.collection.count() == 0:
            n = self.ingest()
            print(f"[retriever] Empty store detected, ingested {n} chunks")
          

    def ingest(self, file_path: str = "data/disease_info.txt") -> int:
        text = Path(file_path).read_text()
        # Each disease is its own paragraph, separated by blank lines --
        # natural chunk boundaries here, no need for fixed-size splitting.
        chunks = [p.strip() for p in text.split("\n\n") if p.strip()]

        embeddings = self.embedder.encode(chunks).tolist()
        ids = [str(i) for i in range(len(chunks))]
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=chunks)

        return len(chunks)

    def search(self, query: str, k: int = 2) -> list[RetrievedChunk]:
        query_embedding = self.embedder.encode([query]).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=k)

        chunks = []
        for doc, dist in zip(results["documents"][0], results["distances"][0]):
            chunks.append(RetrievedChunk(text=doc, score=1 - dist))
        return chunks
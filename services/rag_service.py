
import requests
import joblib
import numpy as np

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


class RAGService:

    def __init__(
        self,
        embeddings_path="embeddings.joblib",
        ollama_url="http://localhost:11434"
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.embeddings_path = Path(embeddings_path)

        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {self.embeddings_path}"
            )

        self.data = joblib.load(self.embeddings_path)

        required_columns = {
            "title", "number", "start", "end", "text", "embedding"
        }

        missing = required_columns - set(self.data.columns)

        if missing:
            raise ValueError(
                f"Missing embedding columns: {missing}"
            )

        self.embedding_matrix = np.vstack(
            self.data["embedding"].values
        ).astype(np.float32)

    def get_embedding(self, text: str):

        response = requests.post(
            f"{self.ollama_url}/api/embed",
            json={
                "model": "bge-m3",
                "input": text
            },
            timeout=60
        )

        response.raise_for_status()

        return response.json()["embeddings"][0]

    def retrieve(self, query: str, top_k: int = 5):

        query_embedding = self.get_embedding(query)

        scores = cosine_similarity(
            self.embedding_matrix,
            np.array(query_embedding).reshape(1, -1)
        ).flatten()

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in top_indices:

            chunk = self.data.iloc[index]

            results.append({
                "title": str(chunk["title"]),
                "number": int(chunk["number"]),
                "start": float(chunk["start"]),
                "end": float(chunk["end"]),
                "text": str(chunk["text"]),
                "score": float(scores[index])
            })

        return results

    def generate_answer(self, query: str, chunks: list):

        context = "\n\n".join([
            f"""
            Video Title: {chunk['title']}
            Video Number: {chunk['number']}
            Start: {chunk['start']} seconds
            End: {chunk['end']} seconds
            Content: {chunk['text']}
            """
            for chunk in chunks
        ])

        prompt = f"""
        You are an AI Teaching Assistant.

        Answer the student's question using the
        provided lecture context.

        Context:
        {context}

        Student Question:
        {query}

        Instructions:
        1. Explain concepts clearly and simply.
        2. Mention relevant video titles and numbers.
        3. Mention timestamps where the concept is taught.
        4. If the context does not contain the answer,
           clearly say that the course material does not
           provide enough information.
        """

        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        return response.json()["response"]

    def ask(self, query: str, top_k: int = 5):

        chunks = self.retrieve(query, top_k)

        answer = self.generate_answer(query, chunks)

        return {
            "question": query,
            "answer": answer,
            "retrieved_chunks": chunks
        }

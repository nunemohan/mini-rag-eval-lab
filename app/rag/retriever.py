
import numpy as np
from openai import OpenAI

from app.config import OPENAI_API_KEY, EMBEDDING_MODEL, TOP_K
from app.data.knowledge_base import KNOWLEDGE_BASE


class Retriever:

    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)

        self.documents = KNOWLEDGE_BASE
        self.document_embeddings = self._create_document_embeddings()

    def _get_embeddings(self, texts):
        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )

        return np.array([
            item.embedding for item in response.data
        ])

    def _create_document_embeddings(self):
        texts = [
            document["content"]
            for document in self.documents
        ]

        return self._get_embeddings(texts)

    def retrieve(self, question, top_k=TOP_K):

        query_embedding = self._get_embeddings([question])[0]

        # Cosine similarity
        document_norms = np.linalg.norm(
            self.document_embeddings, axis=1
        )
        query_norm = np.linalg.norm(query_embedding)

        similarities = np.dot(
            self.document_embeddings, query_embedding
        ) / (document_norms * query_norm)

        # Retrieve Top-K document indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append({
                "id": self.documents[index]["id"],
                "content": self.documents[index]["content"],
                "score": float(similarities[index])
            })

        return results

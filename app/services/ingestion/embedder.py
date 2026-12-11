import os
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from pinecone import Pinecone

class PineconeIngestionPipeline:
    def __init__(self, index_name: str, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(model_name = embedding_model_name)
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        self.index = self.pc.Index(index_name)

    def upsert_in_batches(self, documents: List[Document], batch_size: int = 100) -> int:
        total_upserted = 0

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            texts = [doc.page_content for doc in batch]

            embeds = self.embeddings.embed_documents(texts)

            vectors_to_upsert = []
            for doc, emb in zip(batch, embeds):
                chunk_id = doc.metadata['chunk_id']

                metadata_payload = {**doc.metadata, 'text': doc.page_content}
                vectors_to_upsert.append((chunk_id, emb, metadata_payload))

            self.index.upsert(vectors = vectors_to_upsert)
            total_upserted += len(vectors_to_upsert)

        return total_upserted




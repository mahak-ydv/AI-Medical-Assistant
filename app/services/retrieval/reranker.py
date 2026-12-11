import logging
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.retrievers import ContextualCompressionRetriever
from app.services.retrieval.pinecone_client import MedicalRetrievalService

logger = logging.getLogger('api.retrieval.reranker')

class MedicalRerankingRetrieverService():
    def __init__(self, base_retriever=None, rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_n: int = 5, device: str = "cpu"):
        self.base_retriever = base_retriever if base_retriever is not None else MedicalRetrievalService()
        self.cross_encoder_model = HuggingFaceCrossEncoder(model_name = rerank_model_name, model_kwargs={"device": device})
        self.compressor = CrossEncoderReranker(model = self.cross_encoder_model, top_n = top_n)
        self.compression_retriever = ContextualCompressionRetriever(base_compressor = self.compressor, base_retriever = self.base_retriever)

    def get_relevant_clinical_context(self, query: str) -> List[Document]:
        try:
            reranked_docs = self.compression_retriever.invoke(query)
            logger.info(f"Reranked {len(reranked_docs)} documents for query: '{query}'")
            return reranked_docs
        except Exception as e:
            logger.error(f"Error during reranking: {str(e)}")
            return []


import os
import time
import logging
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# 1. CRITICAL FIX: Import from pydantic.v1 to match LangChain's BaseRetriever
from pydantic.v1 import Field, PrivateAttr

from pinecone import Pinecone
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.callbacks import CallbackManagerForRetrieverRun

logger = logging.getLogger('api.retrieval')
load_dotenv()


class MedicalRetrievalService(BaseRetriever):
    """
    Stage-1 Native LangChain BaseRetriever for Medical RAG.
    Fetches candidate chunks from Pinecone using Cosine Similarity.
    """
    # 2. MANDATORY: Declare ALL serializable fields at the class level
    index_name: str = Field(default="medical-index")
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    min_similarity_score: float = Field(default=0.0)
    timeout_seconds: float = Field(default=0.120)
    specialty_filter: Optional[str] = Field(default=None)

    # 3. MANDATORY: Declare SDK objects using pydantic.v1 PrivateAttr
    _embeddings: HuggingFaceEmbeddings = PrivateAttr()
    _pc: Pinecone = PrivateAttr()
    _index: Any = PrivateAttr()

    def __init__(
        self,
        index_name: Optional[str] = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        min_similarity_score: float = 0,
        timeout_seconds: float = 0.120,
        specialty_filter: Optional[str] = None,
        **kwargs: Any,
    ):
        # Resolve index name from param or environment
        resolved_index = "medical-index"

        # 4. Pass Pydantic schema fields to super().__init__() so Pydantic registers them
        super().__init__(
            index_name=resolved_index,
            embedding_model_name=embedding_model_name,
            min_similarity_score=min_similarity_score,
            timeout_seconds=timeout_seconds,
            specialty_filter=specialty_filter,
            **kwargs,
        )

        # 5. Initialize private SDK attributes after super().__init__()
        self._embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model_name)
        self._pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"), environment=os.getenv("PINECONE_ENVIRONMENT"))
        self._index = self._pc.Index("medical-index")

    def retrieve_clinical_context(
        self, 
        query: str, 
        top_k: int = 10, 
        specialty_filter: Optional[str] = None
    ) -> List[Document]:
        start_time = time.perf_counter()
        query_vector = self._embeddings.embed_query(query)

        active_filter = specialty_filter or self.specialty_filter
        filter_dict: Dict[str, Any] = {}
        if active_filter and active_filter.lower() != "all":
            filter_dict["specialty"] = {"$eq": active_filter}

        try:
            response = self._index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True,
                filter=filter_dict if filter_dict else None,
            )
        except Exception as e:
            logger.error(f"Pinecone retrieval failed or timed out: {str(e)}")
            return []

        valid_documents = []
        for match in response.get("matches", []):
            score = match.get("score", 0.0)
            if score >= self.min_similarity_score:
                metadata = match.get("metadata", {})
                content = metadata.pop("text", "")
                metadata["similarity_score"] = round(score, 4)
                valid_documents.append(
                    Document(page_content=content, metadata=metadata)
                )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        logger.info(
            f"Retrieval completed in {elapsed_ms:.2f}ms | "
            f"Retrieved: {len(valid_documents)} docs (filter: {active_filter})"
        )
        return valid_documents

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        """
        Mandatory LangChain protocol hook.
        Enables .invoke(query) and compatibility with ContextualCompressionRetriever.
        """
        return self.retrieve_clinical_context(
            query=query,
            top_k=15,
            specialty_filter=self.specialty_filter,
        )
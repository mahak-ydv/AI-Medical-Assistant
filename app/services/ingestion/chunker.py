from typing import List
import hashlib
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class ClinicalChunker:
    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size = chunk_size,
            chunk_overlap = chunk_overlap,
            separators = ["\n\n", "\n", ". ", " ", ""],
            keep_separator = True
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        chunked_documents = self.splitter.split_documents(documents)

        for idx, doc in enumerate(chunked_documents):
            source_file = doc.metadata.get('source_file', 'unknown')
            page = doc.metadata.get('page', 0)

            chunk_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()[:8]
            doc.metadata["chunk_id"] = f"{source_file}_p{page}_c{idx}_{chunk_hash}"

        return chunked_documents



import hashlib
import logging
from pathlib import Path
from typing import List, Union
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class MedicalDocumentLoader:
    def __init__(self, data_directory: Union[str, Path]):
        self.data_directory = Path(data_directory)

    def _infer_speciality(self, pdf_path: Path) -> str:
        source_path = pdf_path.relative_to(self.data_directory).as_posix().lower()
        if "pediatric" in source_path:
            return "Pediatrics"
        elif "derm" in source_path:
            return "Dermatology"
        elif "cardio" in source_path:
            return "Cardiology"
        else:
            return "General Medicine"

    def _generate_doc_id(self, file_path: Path) -> str:
        relative_path = file_path.relative_to(self.data_directory).as_posix()
        return hashlib.md5(relative_path.encode("utf-8")).hexdigest()

    def load_documents(self) -> List[Document]:
        if not self.data_directory.is_dir():
            raise FileNotFoundError(f"PDF data directory does not exist: {self.data_directory}")

        pdf_paths = sorted(
            path for path in self.data_directory.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not pdf_paths:
            raise FileNotFoundError(f"No PDF files found under: {self.data_directory}")

        enriched_docs = []
        failed_paths = []
        for pdf_path in pdf_paths:
            try:
                docs = PyPDFLoader(str(pdf_path)).load()
                if not docs:
                    raise ValueError("No pages were extracted from the PDF.")

                doc_id = self._generate_doc_id(pdf_path)
                specialty = self._infer_speciality(pdf_path)

                for page_idx, doc in enumerate(docs):
                    doc.metadata.update({
                        "doc_id": doc_id,
                        "source_file": pdf_path.name,
                        "specialty": specialty,
                        "page": page_idx + 1
                    })
                    enriched_docs.append(doc)
                logger.info("Loaded %d pages from %s", len(docs), pdf_path)
            except Exception:
                failed_paths.append(pdf_path)
                logger.exception("Failed to load PDF: %s", pdf_path)

        if failed_paths:
            failed_files = ", ".join(str(path) for path in failed_paths)
            raise RuntimeError(
                f"Failed to load {len(failed_paths)} of {len(pdf_paths)} PDFs: {failed_files}"
            )

        return enriched_docs
        

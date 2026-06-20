"""FAISS vector store for 500+ municipal policy document retrieval."""
import os
import hashlib
from typing import List, Optional, Dict
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pypdf import PdfReader
from app.config import get_settings
from app.models.schemas import RetrievedContext, VectorStoreStats

settings = get_settings()


class VectorStoreService:
    """Service for managing FAISS vector store of 500+ municipal policy documents."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model
        )
        self.vector_store_path = settings.vector_store_path
        self.documents_path = settings.documents_path
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._vector_store: Optional[FAISS] = None
        self._document_registry: Dict[str, str] = {}  # filename -> hash

    def _get_index_path(self) -> str:
        return os.path.join(self.vector_store_path, "faiss_index")

    def _get_registry_path(self) -> str:
        return os.path.join(self.vector_store_path, "document_registry.json")

    async def load_or_create(self) -> FAISS:
        """Load existing FAISS index or create empty one."""
        index_path = self._get_index_path()

        if os.path.exists(index_path):
            self._vector_store = FAISS.load_local(
                index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            # Load registry
            import json
            if os.path.exists(self._get_registry_path()):
                with open(self._get_registry_path(), "r") as f:
                    self._document_registry = json.load(f)
            return self._vector_store

        dummy_doc = Document(page_content="Policy document index initialized.", metadata={"source": "init"})
        self._vector_store = FAISS.from_documents([dummy_doc], self.embeddings)
        self._save()
        return self._vector_store

    def _save(self) -> None:
        """Persist vector store and registry to disk."""
        if self._vector_store:
            os.makedirs(self.vector_store_path, exist_ok=True)
            self._vector_store.save_local(self._get_index_path())
            import json
            with open(self._get_registry_path(), "w") as f:
                json.dump(self._document_registry, f)

    def _file_hash(self, filepath: str) -> str:
        """Compute MD5 hash of file to detect changes."""
        hasher = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    async def ingest_pdf(self, pdf_path: str, document_name: Optional[str] = None) -> dict:
        """Ingest a single PDF into the vector store."""
        if not document_name:
            document_name = os.path.basename(pdf_path)

        # Check if already ingested and unchanged
        current_hash = self._file_hash(pdf_path)
        if document_name in self._document_registry:
            if self._document_registry[document_name] == current_hash:
                return {
                    "document_name": document_name,
                    "status": "skipped",
                    "reason": "Already indexed and unchanged",
                }

        reader = PdfReader(pdf_path)
        pages_processed = 0
        all_chunks = []

        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if not text or not text.strip():
                continue

            chunks = self.text_splitter.split_text(text)

            for chunk in chunks:
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": document_name,
                        "page_number": page_num,
                        "document_name": document_name,
                        "chunk_index": len(all_chunks),
                    }
                )
                all_chunks.append(doc)

            pages_processed += 1

        if not self._vector_store:
            await self.load_or_create()

        if len(all_chunks) > 0:
            self._vector_store.add_documents(all_chunks)
            self._document_registry[document_name] = current_hash
            self._save()

        return {
            "document_name": document_name,
            "pages_processed": pages_processed,
            "chunks_created": len(all_chunks),
            "status": "success",
        }

    async def ingest_all_pdfs(self) -> List[dict]:
        """Batch ingest all PDFs in the documents directory."""
        results = []

        if not os.path.exists(self.documents_path):
            return results

        pdf_files = [f for f in os.listdir(self.documents_path) if f.lower().endswith(".pdf")]

        for filename in pdf_files:
            pdf_path = os.path.join(self.documents_path, filename)
            try:
                result = await self.ingest_pdf(pdf_path)
                results.append(result)
            except Exception as e:
                results.append({
                    "document_name": filename,
                    "status": "failed",
                    "error_message": str(e),
                })

        return results

    async def retrieve(self, query: str, k: int = None, filter_dict: Optional[dict] = None) -> List[RetrievedContext]:
        """Retrieve relevant policy chunks for a query."""
        if k is None:
            k = settings.top_k_retrieval

        if not self._vector_store:
            await self.load_or_create()

        docs_with_scores = self._vector_store.similarity_search_with_score(query, k=k, filter=filter_dict)

        contexts = []
        for i, (doc, score) in enumerate(docs_with_scores):
            normalized_score = min(1.0, max(0.0, 1.0 / (1.0 + score)))

            contexts.append(RetrievedContext(
                chunk_id=f"chunk_{i}_{doc.metadata.get('chunk_index', 0)}",
                document_name=doc.metadata.get("document_name", "Unknown"),
                page_number=doc.metadata.get("page_number"),
                section_title=doc.metadata.get("section_title"),
                text=doc.page_content[:1500],
                score=round(normalized_score, 3),
            ))

        return contexts

    async def get_stats(self) -> VectorStoreStats:
        """Get vector store statistics."""
        if not self._vector_store:
            await self.load_or_create()

        index = self._vector_store.index
        total_chunks = sum(1 for _ in self._vector_store.docstore._dict.values()) if hasattr(self._vector_store, 'docstore') else index.ntotal

        return VectorStoreStats(
            total_vectors=index.ntotal,
            embedding_dimension=index.d,
            documents_indexed=len(self._document_registry),
            total_chunks=total_chunks,
        )


_vector_store_service: Optional[VectorStoreService] = None

def get_vector_store_service() -> VectorStoreService:
    global _vector_store_service
    if _vector_store_service is None:
        _vector_store_service = VectorStoreService()
    return _vector_store_service

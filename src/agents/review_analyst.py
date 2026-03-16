"""
Review Analyst - RAG component for customer review analysis.
Uses ChromaDB for vector storage and Ollama for embeddings.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import chromadb
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from ..core.database_manager import DatabaseManager
from ..core.config import Settings
from ..utils.logger import setup_logger, ThoughtType


@dataclass
class RAGResult:
    """
    Structured result from RAG analysis.
    
    Attributes:
        question: Original user question
        answer: Generated answer
        source_reviews: Reviews used as context
        num_sources: Number of reviews retrieved
        success: Whether the analysis succeeded
        error: Error message if failed
    """
    question: str
    answer: Optional[str] = None
    source_reviews: Optional[List[Dict[str, Any]]] = None
    num_sources: int = 0
    success: bool = True
    error: Optional[str] = None


class ReviewAnalyst:
    """
    RAG-based analyst for customer review analysis.
    
    This component:
    - Ingests reviews from the SQLite database into ChromaDB
    - Retrieves relevant reviews based on semantic similarity
    - Generates insights using the retrieved context
    
    Ideal for questions like:
    - "What are customers complaining about?"
    - "What do customers love about delivery?"
    - "Summarize negative reviews about electronics"
    
    Example:
        >>> analyst = ReviewAnalyst(db_manager, settings)
        >>> analyst.build_index()  # One-time indexing
        >>> result = analyst.analyze("What are the main complaints?")
        >>> print(result.answer)
    """
    
    ANALYSIS_PROMPT = """You are a customer review analyst for Olist, a Brazilian e-commerce platform.
Analyze the following customer reviews to answer the user's question.

## Retrieved Reviews:
{context}

## User Question:
{question}

## Instructions:
1. Base your answer ONLY on the provided reviews
2. Quote specific reviews when relevant (use "..." format)
3. Identify patterns and common themes
4. If reviews are mixed, present both perspectives
5. Mention the review scores when relevant
6. If the reviews don't contain relevant information, say so

Provide a clear, structured analysis:"""

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Optional[Settings] = None
    ):
        """
        Initialize the Review Analyst.
        
        Args:
            db_manager: DatabaseManager for accessing reviews
            settings: Configuration settings
        """
        self.db_manager = db_manager
        self.settings = settings or Settings()
        self.logger = setup_logger("ReviewAnalyst")
        
        # Initialize embeddings (local Ollama)
        self.embeddings = OllamaEmbeddings(
            model=self.settings.embedding_model,
            base_url=self.settings.ollama_base_url
        )
        
        # Initialize LLM
        self.llm = ChatOllama(
            model=self.settings.ollama_model,
            base_url=self.settings.ollama_base_url,
            temperature=0.3,  # Slightly creative for analysis
        )
        
        # ChromaDB vector store
        self._vectorstore: Optional[Chroma] = None
        self._retriever = None
        
        # RAG chain
        self._chain = None
        
        self.logger.thought(
            ThoughtType.REASONING,
            "ReviewAnalyst initialized",
            f"Embedding model: {self.settings.embedding_model}"
        )
    
    def _load_reviews_from_db(self) -> List[Document]:
        """
        Load reviews from SQLite and convert to LangChain Documents.
        
        Returns:
            List of Document objects with review content and metadata
        """
        self.logger.thought(ThoughtType.REASONING, "Loading reviews from database...")
        
        query = """
        SELECT 
            r.review_id,
            r.order_id,
            r.review_score,
            r.review_comment_title,
            r.review_comment_message,
            r.review_creation_date,
            o.order_status
        FROM order_reviews r
        LEFT JOIN orders o ON r.order_id = o.order_id
        WHERE r.review_comment_message IS NOT NULL 
          AND r.review_comment_message != ''
        """
        
        columns, rows = self.db_manager.execute_query(query)
        
        documents = []
        for row in rows:
            # Create document content
            review_data = dict(zip(columns, row))
            
            content = f"""Review Score: {review_data['review_score']}/5
Title: {review_data['review_comment_title'] or 'No title'}
Comment: {review_data['review_comment_message']}
Order Status: {review_data['order_status']}"""
            
            # Metadata for filtering
            metadata = {
                "review_id": review_data['review_id'],
                "order_id": review_data['order_id'],
                "review_score": review_data['review_score'],
                "order_status": review_data['order_status'],
                "review_date": str(review_data['review_creation_date'])
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
        
        self.logger.thought(
            ThoughtType.REASONING,
            f"Loaded {len(documents)} reviews with comments"
        )
        
        return documents
    
    def build_index(self, force_rebuild: bool = False) -> int:
        """
        Build or load the ChromaDB vector index.
        
        Args:
            force_rebuild: If True, rebuild even if index exists
            
        Returns:
            Number of documents indexed
        """
        self.logger.step(1, "Building Review Vector Index")
        
        persist_dir = str(self.settings.chroma_persist_dir)
        collection_name = self.settings.chroma_collection_name
        
        # Check if index already exists
        if not force_rebuild:
            try:
                self._vectorstore = Chroma(
                    collection_name=collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=persist_dir
                )
                
                # Check if collection has documents
                count = self._vectorstore._collection.count()
                if count > 0:
                    self.logger.thought(
                        ThoughtType.REASONING,
                        f"Loaded existing index with {count} documents"
                    )
                    self._setup_chain()
                    return count
            except Exception:
                pass  # Will rebuild
        
        # Delete existing collection if force_rebuild
        if force_rebuild:
            try:
                client = chromadb.PersistentClient(path=persist_dir)
                client.delete_collection(collection_name)
                self.logger.thought(ThoughtType.REASONING, "Deleted existing collection for rebuild")
            except Exception:
                pass  # Collection might not exist
        
        # Load and index reviews
        self.logger.thought(ThoughtType.RAG_SEARCH, "Building new vector index...")
        
        documents = self._load_reviews_from_db()
        
        if not documents:
            self.logger.warning("No reviews found to index")
            return 0
        
        # Create vector store with documents in batches with progress bar
        self.logger.thought(ThoughtType.REASONING, f"Embedding {len(documents)} documents...")
        
        batch_size = 500
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        # First batch creates the vectorstore
        first_batch = documents[:batch_size]
        self._vectorstore = Chroma.from_documents(
            documents=first_batch,
            embedding=self.embeddings,
            collection_name=collection_name,
            persist_directory=persist_dir
        )
        
        # Remaining batches add to existing vectorstore
        if len(documents) > batch_size:
            for i in tqdm(range(1, total_batches), desc="Embedding reviews", unit="batch"):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(documents))
                batch = documents[start_idx:end_idx]
                self._vectorstore.add_documents(batch)
        
        self._setup_chain()
        
        self.logger.thought(
            ThoughtType.REASONING,
            f"Index built successfully",
            f"Indexed {len(documents)} reviews"
        )
        
        return len(documents)
    
    def _setup_chain(self):
        """Set up the RAG chain for question answering."""
        if self._vectorstore is None:
            raise ValueError("Vector store not initialized. Call build_index() first.")
        
        # Create retriever
        self._retriever = self._vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}  # Retrieve top 10 relevant reviews
        )
        
        # Create prompt template
        prompt = ChatPromptTemplate.from_template(self.ANALYSIS_PROMPT)
        
        # Build RAG chain
        def format_docs(docs: List[Document]) -> str:
            return "\n\n---\n\n".join([
                f"[Review {i+1} - Score: {doc.metadata.get('review_score', 'N/A')}/5]\n{doc.page_content}"
                for i, doc in enumerate(docs)
            ])
        
        self._chain = (
            {"context": self._retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def analyze(self, question: str, k: int = 10) -> RAGResult:
        """
        Analyze reviews to answer a question.
        
        Args:
            question: User question about reviews
            k: Number of reviews to retrieve
            
        Returns:
            RAGResult with answer and source reviews
        """
        self.logger.separator()
        self.logger.step(1, "Analyzing Reviews with RAG")
        self.logger.thought(ThoughtType.REASONING, "Question:", question)
        
        result = RAGResult(question=question)
        
        try:
            # Ensure index is built
            if self._vectorstore is None:
                self.build_index()
            
            # Retrieve relevant reviews
            self.logger.thought(ThoughtType.RAG_SEARCH, f"Retrieving top {k} relevant reviews...")
            
            docs = self._retriever.invoke(question)
            
            result.source_reviews = [
                {
                    "content": doc.page_content,
                    "score": doc.metadata.get("review_score"),
                    "order_id": doc.metadata.get("order_id")
                }
                for doc in docs
            ]
            result.num_sources = len(docs)
            
            self.logger.thought(
                ThoughtType.RAG_CONTEXT,
                f"Retrieved {len(docs)} reviews",
                f"Score distribution: {[d.metadata.get('review_score') for d in docs]}"
            )
            
            # Generate answer
            self.logger.thought(ThoughtType.REASONING, "Generating analysis...")
            
            result.answer = self._chain.invoke(question)
            
            self.logger.thought(
                ThoughtType.FINAL_ANSWER,
                "Analysis complete",
                result.answer[:500] if result.answer else "No answer"
            )
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            self.logger.error(f"Review analysis failed: {question}", e)
        
        return result
    
    def search_reviews(
        self,
        query: str,
        k: int = 5,
        score_filter: Optional[int] = None
    ) -> List[Document]:
        """
        Search for reviews without generating an answer.
        
        Useful for exploratory analysis.
        
        Args:
            query: Search query
            k: Number of results
            score_filter: Optional filter by review score (1-5)
            
        Returns:
            List of matching review documents
        """
        if self._vectorstore is None:
            self.build_index()
        
        # Apply score filter if specified
        filter_dict = None
        if score_filter is not None:
            filter_dict = {"review_score": score_filter}
        
        return self._vectorstore.similarity_search(
            query,
            k=k,
            filter=filter_dict
        )
    
    def get_index_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the indexed reviews.
        
        Returns:
            Dictionary with index statistics
        """
        if self._vectorstore is None:
            return {"status": "not_initialized"}
        
        try:
            count = self._vectorstore._collection.count()
            return {
                "status": "ready",
                "document_count": count,
                "collection_name": self.settings.chroma_collection_name,
                "persist_directory": str(self.settings.chroma_persist_dir)
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

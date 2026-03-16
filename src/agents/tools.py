"""
CrewAI Tools for Olist AI Analyst.
Custom tools for SQL queries and RAG-based review analysis.
"""

from typing import Optional, List, Dict, Any, Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool

from tqdm import tqdm
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import chromadb

from ..core.database_manager import DatabaseManager
from ..core.config import Settings
from ..utils.logger import setup_logger, ThoughtType


# ============================================================================
# SQL Tools
# ============================================================================

class SQLQueryInput(BaseModel):
    """Input schema for SQL query tool."""
    query: str = Field(description="The SQL query to execute against the Olist database")


class ExecuteSQLTool(BaseTool):
    """
    Tool to execute SQL queries against the Olist e-commerce database.
    Returns the query results as formatted text.
    """
    name: str = "execute_sql_query"
    description: str = """Execute a SQL query against the Olist e-commerce database.
    Use this tool when you need to get data from the database.
    The database contains tables: orders, order_items, order_payments, order_reviews, 
    products, sellers, customers, geolocation, product_category_name_translation.
    Always write valid SQLite syntax."""
    args_schema: Type[BaseModel] = SQLQueryInput
    
    db_manager: DatabaseManager = None
    
    def __init__(self, db_manager: DatabaseManager, **kwargs):
        super().__init__(**kwargs)
        self.db_manager = db_manager
    
    def _run(self, query: str) -> str:
        """Execute the SQL query and return formatted results."""
        logger = setup_logger("SQLTool")
        logger.thought(ThoughtType.SQL_GENERATION, "Executing SQL:", query)
        
        try:
            columns, rows = self.db_manager.execute_query(query)
            
            if not rows:
                return "Query executed successfully but returned no results."
            
            # Format results as a readable table
            result_lines = []
            result_lines.append(f"Columns: {', '.join(columns)}")
            result_lines.append(f"Total rows: {len(rows)}")
            result_lines.append("-" * 50)
            
            # Show up to 20 rows
            for i, row in enumerate(rows[:20]):
                row_dict = dict(zip(columns, row))
                result_lines.append(f"Row {i+1}: {row_dict}")
            
            if len(rows) > 20:
                result_lines.append(f"... and {len(rows) - 20} more rows")
            
            return "\n".join(result_lines)
            
        except Exception as e:
            return f"SQL Error: {str(e)}"


class GetSchemaInput(BaseModel):
    """Input schema for get schema tool."""
    table_name: Optional[str] = Field(
        default=None, 
        description="Optional: specific table name to get schema for. If not provided, returns all tables."
    )


class GetDatabaseSchemaTool(BaseTool):
    """
    Tool to get the database schema information.
    Use this before writing SQL queries to understand the table structure.
    """
    name: str = "get_database_schema"
    description: str = """Get the database schema including table names, columns, and relationships.
    Use this tool FIRST before writing any SQL query to understand the database structure.
    You can optionally specify a table name to get details for a specific table."""
    args_schema: Type[BaseModel] = GetSchemaInput
    
    db_manager: DatabaseManager = None
    
    def __init__(self, db_manager: DatabaseManager, **kwargs):
        super().__init__(**kwargs)
        self.db_manager = db_manager
    
    def _run(self, table_name: Optional[str] = None) -> str:
        """Get schema information."""
        if table_name:
            info = self.db_manager.get_table_info(table_name)
            result = [f"Table: {table_name} ({info['row_count']:,} rows)"]
            result.append("Columns:")
            for col in info['columns']:
                pk = " [PK]" if col['primary_key'] else ""
                result.append(f"  - {col['name']}: {col['type']}{pk}")
            return "\n".join(result)
        else:
            schema = self.db_manager.get_schema_for_llm(include_samples=False)
            relationships = self.db_manager.get_table_relationships()
            return schema + "\n" + relationships


# ============================================================================
# RAG Tools
# ============================================================================

class ReviewSearchInput(BaseModel):
    """Input schema for review search tool."""
    query: str = Field(description="Search query to find relevant customer reviews")
    num_results: int = Field(default=10, description="Number of reviews to retrieve (default: 10)")


class SearchReviewsTool(BaseTool):
    """
    Tool to search customer reviews using semantic similarity.
    Returns relevant reviews based on the query.
    """
    name: str = "search_customer_reviews"
    description: str = """Search through customer reviews using semantic similarity.
    Use this tool when you need to understand customer sentiment, complaints, or feedback.
    Returns the most relevant reviews based on your query.
    Reviews include: score (1-5), title, comment, and order status."""
    args_schema: Type[BaseModel] = ReviewSearchInput
    
    vectorstore: Chroma = None
    settings: Settings = None
    
    def __init__(self, vectorstore: Chroma, settings: Settings, **kwargs):
        super().__init__(**kwargs)
        self.vectorstore = vectorstore
        self.settings = settings
    
    def _run(self, query: str, num_results: int = 10) -> str:
        """Search reviews and return formatted results."""
        logger = setup_logger("RAGTool")
        logger.thought(ThoughtType.RAG_SEARCH, f"Searching reviews for: {query}")
        
        try:
            docs = self.vectorstore.similarity_search(query, k=num_results)
            
            if not docs:
                return "No relevant reviews found for your query."
            
            result_lines = [f"Found {len(docs)} relevant reviews:\n"]
            
            for i, doc in enumerate(docs, 1):
                score = doc.metadata.get('review_score', 'N/A')
                result_lines.append(f"--- Review {i} (Score: {score}/5) ---")
                result_lines.append(doc.page_content)
                result_lines.append("")
            
            return "\n".join(result_lines)
            
        except Exception as e:
            return f"Search Error: {str(e)}"


class ReviewStatsInput(BaseModel):
    """Input schema for review stats tool."""
    score_filter: Optional[int] = Field(
        default=None,
        description="Optional: filter by review score (1-5)"
    )


class GetReviewStatsTool(BaseTool):
    """
    Tool to get statistics about customer reviews.
    """
    name: str = "get_review_statistics"
    description: str = """Get statistics about the indexed customer reviews.
    Returns count of reviews, score distribution, and other metadata."""
    args_schema: Type[BaseModel] = ReviewStatsInput
    
    vectorstore: Chroma = None
    
    def __init__(self, vectorstore: Chroma, **kwargs):
        super().__init__(**kwargs)
        self.vectorstore = vectorstore
    
    def _run(self, score_filter: Optional[int] = None) -> str:
        """Get review statistics."""
        try:
            count = self.vectorstore._collection.count()
            return f"Total indexed reviews: {count:,}"
        except Exception as e:
            return f"Error getting stats: {str(e)}"


# ============================================================================
# Tool Factory
# ============================================================================

class ToolFactory:
    """
    Factory class to create and manage CrewAI tools.
    Handles initialization of vector store and tools.
    """
    
    def __init__(self, db_manager: DatabaseManager, settings: Optional[Settings] = None):
        self.db_manager = db_manager
        self.settings = settings or Settings()
        self.logger = setup_logger("ToolFactory")
        
        self._vectorstore: Optional[Chroma] = None
        self._embeddings = None
    
    def _init_embeddings(self):
        """Initialize embeddings model."""
        if self._embeddings is None:
            self._embeddings = OllamaEmbeddings(
                model=self.settings.embedding_model,
                base_url=self.settings.ollama_base_url
            )
        return self._embeddings
    
    def _init_vectorstore(self, force_rebuild: bool = False) -> Chroma:
        """Initialize or load the ChromaDB vector store."""
        if self._vectorstore is not None and not force_rebuild:
            return self._vectorstore
        
        persist_dir = str(self.settings.chroma_persist_dir)
        collection_name = self.settings.chroma_collection_name
        embeddings = self._init_embeddings()
        
        # Try to load existing index
        if not force_rebuild:
            try:
                self._vectorstore = Chroma(
                    collection_name=collection_name,
                    embedding_function=embeddings,
                    persist_directory=persist_dir
                )
                count = self._vectorstore._collection.count()
                if count > 0:
                    self.logger.thought(
                        ThoughtType.REASONING,
                        f"Loaded existing vector index with {count} documents"
                    )
                    return self._vectorstore
            except Exception:
                pass
        
        # Build new index
        self.logger.thought(ThoughtType.REASONING, "Building new vector index...")
        documents = self._load_reviews()
        
        if not documents:
            raise ValueError("No reviews found to index")
        
        # Delete existing collection if rebuilding
        if force_rebuild:
            try:
                client = chromadb.PersistentClient(path=persist_dir)
                client.delete_collection(collection_name)
            except Exception:
                pass
        
        # Create vectorstore in batches
        batch_size = 500
        first_batch = documents[:batch_size]
        
        self._vectorstore = Chroma.from_documents(
            documents=first_batch,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=persist_dir
        )
        
        # Add remaining batches
        if len(documents) > batch_size:
            total_batches = (len(documents) + batch_size - 1) // batch_size
            for i in tqdm(range(1, total_batches), desc="Indexing reviews", unit="batch"):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(documents))
                batch = documents[start_idx:end_idx]
                self._vectorstore.add_documents(batch)
        
        self.logger.thought(
            ThoughtType.REASONING,
            f"Indexed {len(documents)} reviews successfully"
        )
        
        return self._vectorstore
    
    def _load_reviews(self) -> List[Document]:
        """Load reviews from database."""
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
            review_data = dict(zip(columns, row))
            
            content = f"""Review Score: {review_data['review_score']}/5
Title: {review_data['review_comment_title'] or 'No title'}
Comment: {review_data['review_comment_message']}
Order Status: {review_data['order_status']}"""
            
            metadata = {
                "review_id": review_data['review_id'],
                "order_id": review_data['order_id'],
                "review_score": review_data['review_score'],
                "order_status": review_data['order_status'],
                "review_date": str(review_data['review_creation_date'])
            }
            
            documents.append(Document(page_content=content, metadata=metadata))
        
        self.logger.thought(ThoughtType.REASONING, f"Loaded {len(documents)} reviews")
        return documents
    
    def get_sql_tools(self) -> List[BaseTool]:
        """Get SQL-related tools."""
        return [
            ExecuteSQLTool(db_manager=self.db_manager),
            GetDatabaseSchemaTool(db_manager=self.db_manager)
        ]
    
    def get_rag_tools(self, ensure_index: bool = True) -> List[BaseTool]:
        """Get RAG-related tools."""
        if ensure_index:
            self._init_vectorstore()
        
        return [
            SearchReviewsTool(vectorstore=self._vectorstore, settings=self.settings),
            GetReviewStatsTool(vectorstore=self._vectorstore)
        ]
    
    def get_all_tools(self) -> List[BaseTool]:
        """Get all available tools."""
        return self.get_sql_tools() + self.get_rag_tools()
    
    def build_index(self, force_rebuild: bool = False) -> int:
        """Build or rebuild the vector index."""
        self._init_vectorstore(force_rebuild=force_rebuild)
        return self._vectorstore._collection.count()
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get vector index statistics."""
        if self._vectorstore is None:
            return {"status": "not_initialized"}
        
        try:
            count = self._vectorstore._collection.count()
            return {
                "status": "ready",
                "document_count": count,
                "collection_name": self.settings.chroma_collection_name
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

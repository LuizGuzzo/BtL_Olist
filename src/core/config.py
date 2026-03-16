"""
Configuration settings for the Olist AI Agent.
Uses Pydantic for validation and environment variable support.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Settings:
    """
    Application settings with sensible defaults for local development.
    
    Attributes:
        db_path: Path to the SQLite database
        ollama_model: Name of the Ollama model to use
        ollama_base_url: Base URL for Ollama API
        chroma_persist_dir: Directory to persist ChromaDB data
        embedding_model: Model to use for embeddings
        verbose: Enable verbose logging for agent thoughts
        max_iterations: Maximum iterations for agent loops
    """
    
    # Database
    db_path: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "dataset" / "olist.db")
    
    # LLM Configuration (Local Ollama)
    ollama_model: str = "qwen2.5:32b-instruct"
    ollama_base_url: str = "http://localhost:11434"
    
    # Embeddings
    embedding_model: str = "nomic-embed-text"  # Local Ollama embedding model
    
    # ChromaDB
    chroma_persist_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "chroma_db")
    chroma_collection_name: str = "olist_reviews"
    
    # Agent Configuration
    verbose: bool = True
    max_iterations: int = 15
    return_intermediate_steps: bool = True
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    
    # Tracing
    enable_tracing: bool = False
    trace_output_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent / "traces")
    
    def __post_init__(self):
        """Ensure paths are Path objects and create directories if needed."""
        if isinstance(self.db_path, str):
            self.db_path = Path(self.db_path)
        if isinstance(self.chroma_persist_dir, str):
            self.chroma_persist_dir = Path(self.chroma_persist_dir)
        
        # Create chroma directory if it doesn't exist
        self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Create trace directory if tracing is enabled
        if self.enable_tracing:
            if isinstance(self.trace_output_dir, str):
                self.trace_output_dir = Path(self.trace_output_dir)
            self.trace_output_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_env(cls) -> "Settings":
        """Create settings from environment variables."""
        return cls(
            db_path=Path(os.getenv("OLIST_DB_PATH", cls.db_path)),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:32b-instruct"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            verbose=os.getenv("VERBOSE", "true").lower() == "true",
        )

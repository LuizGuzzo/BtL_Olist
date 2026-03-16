"""
Database Manager for the Olist AI Agent.
Handles SQLite connections and schema introspection for LLM context.
"""

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from contextlib import contextmanager

from langchain_community.utilities import SQLDatabase

from ..utils.logger import setup_logger, ThoughtType


class DatabaseManager:
    """
    Manages SQLite database connections and provides schema information
    for LLM context injection.
    
    This class serves as the single source of truth for database operations,
    ensuring consistent connection handling and schema representation.
    
    Attributes:
        db_path: Path to the SQLite database file
        _engine_uri: SQLAlchemy connection string
        _langchain_db: LangChain SQLDatabase instance for agent use
    """
    
    def __init__(self, db_path: Path):
        """
        Initialize the DatabaseManager.
        
        Args:
            db_path: Path to the SQLite database file
            
        Raises:
            FileNotFoundError: If the database file doesn't exist
        """
        self.db_path = Path(db_path)
        self.logger = setup_logger("DatabaseManager")
        
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found at: {self.db_path}")
        
        self._engine_uri = f"sqlite:///{self.db_path}"
        self._langchain_db: Optional[SQLDatabase] = None
        self._schema_cache: Optional[str] = None
        
        self.logger.thought(
            ThoughtType.REASONING,
            "DatabaseManager initialized",
            f"Database path: {self.db_path}"
        )
    
    @contextmanager
    def get_connection(self):
        """
        Context manager for raw SQLite connections.
        
        Yields:
            sqlite3.Connection: Active database connection
            
        Example:
            with db_manager.get_connection() as conn:
                cursor = conn.execute("SELECT * FROM orders LIMIT 5")
                results = cursor.fetchall()
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        try:
            yield conn
        finally:
            conn.close()
    
    def get_langchain_db(self) -> SQLDatabase:
        """
        Get or create the LangChain SQLDatabase instance.
        
        This is the primary interface for the SQL Agent to interact
        with the database.
        
        Returns:
            SQLDatabase: LangChain database wrapper
        """
        if self._langchain_db is None:
            self._langchain_db = SQLDatabase.from_uri(
                self._engine_uri,
                sample_rows_in_table_info=3  # Include sample rows in schema
            )
            self.logger.thought(
                ThoughtType.REASONING,
                "LangChain SQLDatabase created",
                f"URI: {self._engine_uri}"
            )
        return self._langchain_db
    
    def get_table_names(self) -> List[str]:
        """
        Get list of all table names in the database.
        
        Returns:
            List of table names
        """
        with self.get_connection() as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
            return [row[0] for row in cursor.fetchall()]
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific table.
        
        Args:
            table_name: Name of the table
            
        Returns:
            Dictionary with columns, row_count, and sample_data
        """
        with self.get_connection() as conn:
            # Get column info
            cursor = conn.execute(f"PRAGMA table_info({table_name})")
            columns = [
                {
                    "name": row[1],
                    "type": row[2],
                    "nullable": not row[3],
                    "primary_key": bool(row[5])
                }
                for row in cursor.fetchall()
            ]
            
            # Get row count
            cursor = conn.execute(f"SELECT COUNT(*) FROM {table_name}")
            row_count = cursor.fetchone()[0]
            
            # Get sample data
            cursor = conn.execute(f"SELECT * FROM {table_name} LIMIT 3")
            sample_data = [dict(row) for row in cursor.fetchall()]
            
            return {
                "table_name": table_name,
                "columns": columns,
                "row_count": row_count,
                "sample_data": sample_data
            }
    
    def get_schema_for_llm(self, include_samples: bool = True) -> str:
        """
        Generate a formatted schema string optimized for LLM consumption.
        
        This method creates a comprehensive yet concise representation
        of the database schema that helps the LLM understand the data structure.
        
        Args:
            include_samples: Whether to include sample data rows
            
        Returns:
            Formatted schema string
        """
        if self._schema_cache and include_samples:
            return self._schema_cache
        
        tables = self.get_table_names()
        schema_parts = ["# Olist E-commerce Database Schema\n"]
        
        for table in tables:
            info = self.get_table_info(table)
            
            # Table header
            schema_parts.append(f"\n## Table: {table} ({info['row_count']:,} rows)")
            schema_parts.append("Columns:")
            
            # Columns
            for col in info["columns"]:
                pk_marker = " [PK]" if col["primary_key"] else ""
                nullable = " (nullable)" if col["nullable"] else ""
                schema_parts.append(f"  - {col['name']}: {col['type']}{pk_marker}{nullable}")
            
            # Sample data
            if include_samples and info["sample_data"]:
                schema_parts.append("\nSample data:")
                for i, row in enumerate(info["sample_data"][:2], 1):
                    # Truncate long values
                    truncated = {
                        k: (str(v)[:50] + "..." if len(str(v)) > 50 else v)
                        for k, v in row.items()
                    }
                    schema_parts.append(f"  Row {i}: {truncated}")
        
        schema_str = "\n".join(schema_parts)
        
        if include_samples:
            self._schema_cache = schema_str
        
        return schema_str
    
    def get_table_relationships(self) -> str:
        """
        Describe the relationships between tables for LLM context.
        
        Returns:
            Formatted string describing table relationships
        """
        relationships = """
# Table Relationships (Olist E-commerce)

## Core Entity Relationships:
- orders.customer_id → customers.customer_id (1:N - One customer, many orders)
- order_items.order_id → orders.order_id (1:N - One order, many items)
- order_items.product_id → products.product_id (N:1 - Many items, one product)
- order_items.seller_id → sellers.seller_id (N:1 - Many items, one seller)
- order_payments.order_id → orders.order_id (1:N - One order, many payments)
- order_reviews.order_id → orders.order_id (1:1 - One order, one review)

## Dimension Tables:
- products.product_category_name → product_category_name_translation.product_category_name
- customers.customer_zip_code_prefix → geolocation.geolocation_zip_code_prefix
- sellers.seller_zip_code_prefix → geolocation.geolocation_zip_code_prefix

## Key Fields for Analysis:
- Order timeline: order_purchase_timestamp, order_approved_at, order_delivered_timestamp
- Financial: price, freight_value, payment_value
- Quality: review_score (1-5), review_comment_message
"""
        return relationships
    
    def execute_query(self, query: str) -> Tuple[List[str], List[Tuple]]:
        """
        Execute a raw SQL query and return results.
        
        Args:
            query: SQL query string
            
        Returns:
            Tuple of (column_names, rows)
        """
        with self.get_connection() as conn:
            cursor = conn.execute(query)
            columns = [description[0] for description in cursor.description]
            rows = cursor.fetchall()
            return columns, rows
    
    def __repr__(self) -> str:
        return f"DatabaseManager(db_path='{self.db_path}')"

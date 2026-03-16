"""
Custom logging utilities for Chain-of-Thought visibility.
Provides clear, formatted logs for agent reasoning steps.
"""

import logging
import sys
from datetime import datetime
from typing import Optional, Any
from enum import Enum


class ThoughtType(Enum):
    """Types of agent thoughts for colored logging."""
    ROUTING = "🧭 ROUTING"
    SQL_GENERATION = "📊 SQL"
    SQL_RESULT = "📋 RESULT"
    RAG_SEARCH = "🔍 RAG"
    RAG_CONTEXT = "📚 CONTEXT"
    REASONING = "🧠 THINKING"
    FINAL_ANSWER = "✅ ANSWER"
    ERROR = "❌ ERROR"
    WARNING = "⚠️ WARNING"


class AgentLogger:
    """
    Custom logger for agent Chain-of-Thought visibility.
    
    Formats agent reasoning steps in a clear, readable format
    suitable for portfolio demonstration.
    """
    
    def __init__(self, name: str, level: int = logging.INFO):
        """
        Initialize the agent logger.
        
        Args:
            name: Logger name (usually the agent class name)
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Avoid duplicate handlers
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(level)
            formatter = logging.Formatter(
                "%(asctime)s | %(name)-20s | %(message)s",
                datefmt="%H:%M:%S"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
    
    def thought(self, thought_type: ThoughtType, message: str, detail: Optional[str] = None):
        """
        Log an agent thought with type indicator.
        
        Args:
            thought_type: Type of thought (routing, SQL, RAG, etc.)
            message: Main thought message
            detail: Optional detailed information
        """
        header = f"{thought_type.value} | {message}"
        self.logger.info(header)
        
        if detail:
            # Indent detail lines for readability
            for line in detail.strip().split("\n"):
                self.logger.info(f"    └─ {line}")
    
    def step(self, step_num: int, description: str):
        """Log a numbered step in the agent's process."""
        self.logger.info(f"{'─' * 50}")
        self.logger.info(f"📌 STEP {step_num}: {description}")
        self.logger.info(f"{'─' * 50}")
    
    def sql(self, query: str):
        """Log a SQL query with syntax highlighting indication."""
        self.thought(ThoughtType.SQL_GENERATION, "Generated SQL Query:")
        for line in query.strip().split("\n"):
            self.logger.info(f"    │ {line}")
    
    def result(self, data: Any, max_rows: int = 5):
        """Log query results in a formatted way."""
        self.thought(ThoughtType.SQL_RESULT, "Query Results:")
        if isinstance(data, list):
            for i, row in enumerate(data[:max_rows]):
                self.logger.info(f"    │ {row}")
            if len(data) > max_rows:
                self.logger.info(f"    │ ... and {len(data) - max_rows} more rows")
        else:
            self.logger.info(f"    │ {data}")
    
    def error(self, message: str, exception: Optional[Exception] = None):
        """Log an error with optional exception details."""
        self.thought(ThoughtType.ERROR, message)
        if exception:
            self.logger.error(f"    └─ Exception: {type(exception).__name__}: {str(exception)}")
    
    def warning(self, message: str):
        """Log a warning message."""
        self.thought(ThoughtType.WARNING, message)
    
    def separator(self, char: str = "═", length: int = 60):
        """Print a visual separator."""
        self.logger.info(char * length)


def setup_logger(name: str, level: str = "INFO") -> AgentLogger:
    """
    Factory function to create an AgentLogger.
    
    Args:
        name: Logger name
        level: Logging level as string
        
    Returns:
        Configured AgentLogger instance
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    return AgentLogger(name, log_level)

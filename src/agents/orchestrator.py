"""
Olist Orchestrator - The brain that routes questions to the right specialist.
Implements intelligent routing between SQL and RAG agents.
"""

from typing import Optional, Dict, Any, Literal
from dataclasses import dataclass
from enum import Enum

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .sql_specialist import SQLSpecialist, SQLResult
from .review_analyst import ReviewAnalyst, RAGResult
from ..core.database_manager import DatabaseManager
from ..core.config import Settings
from ..utils.logger import setup_logger, ThoughtType


class QueryType(Enum):
    """Classification of user queries."""
    SQL = "sql"           # Numerical/analytical questions
    RAG = "rag"           # Review/sentiment questions  
    HYBRID = "hybrid"     # Needs both SQL and RAG
    UNKNOWN = "unknown"   # Cannot classify


@dataclass
class OrchestratorResult:
    """
    Combined result from the orchestrator.
    
    Attributes:
        question: Original user question
        query_type: How the question was classified
        routing_reasoning: Why this route was chosen
        sql_result: Result from SQL agent (if used)
        rag_result: Result from RAG agent (if used)
        final_answer: Combined or single answer
        success: Overall success status
    """
    question: str
    query_type: QueryType
    routing_reasoning: str
    sql_result: Optional[SQLResult] = None
    rag_result: Optional[RAGResult] = None
    final_answer: Optional[str] = None
    success: bool = True


class OlistOrchestrator:
    """
    Main orchestrator that routes questions to appropriate specialists.
    
    The orchestrator uses an LLM to classify questions into:
    - SQL: Questions about numbers, counts, rankings, aggregations
    - RAG: Questions about customer sentiment, reviews, complaints
    - HYBRID: Questions that need both data and review context
    
    Example:
        >>> orchestrator = OlistOrchestrator(db_manager, settings)
        >>> result = orchestrator.ask("What are the main complaints about delayed orders?")
        >>> print(result.final_answer)
    """
    
    ROUTER_PROMPT = """You are a query router for an e-commerce analytics system.
Classify the user's question into ONE of these categories:

## Categories:

**SQL** - Use for questions about:
- Numbers, counts, totals, averages
- Rankings (top/bottom products, sellers, etc.)
- Time-based trends and comparisons
- Revenue, sales, order statistics
- Product categories, seller performance

**RAG** - Use for questions about:
- Customer opinions and sentiment
- Review analysis and complaints
- What customers say/think/feel
- Qualitative feedback patterns
- Specific review content

**HYBRID** - Use when the question needs BOTH:
- Statistics + customer sentiment (e.g., "Why do products with low ratings sell poorly?")
- Data analysis + review context (e.g., "Show me top sellers and what customers say about them")

## User Question:
{question}

## Your Response:
Respond with ONLY ONE of these words: SQL, RAG, or HYBRID
Then on a new line, briefly explain why (1-2 sentences).

Category:"""

    HYBRID_SYNTHESIS_PROMPT = """You are synthesizing answers from two analysis systems for Olist e-commerce.

## SQL Analysis (Numbers & Data):
{sql_answer}

## Review Analysis (Customer Sentiment):
{rag_answer}

## Original Question:
{question}

## Instructions:
Combine both analyses into a comprehensive answer that:
1. Presents the quantitative data clearly
2. Contextualizes with customer sentiment
3. Highlights any correlations between data and reviews
4. Provides actionable insights

Synthesized Answer:"""

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Optional[Settings] = None,
        lazy_init: bool = True
    ):
        """
        Initialize the Orchestrator.
        
        Args:
            db_manager: DatabaseManager instance
            settings: Configuration settings
            lazy_init: If True, delay specialist initialization until needed
        """
        self.db_manager = db_manager
        self.settings = settings or Settings()
        self.logger = setup_logger("OlistOrchestrator")
        
        # Router LLM (lighter, faster responses)
        self.router_llm = ChatOllama(
            model=self.settings.ollama_model,
            base_url=self.settings.ollama_base_url,
            temperature=0,
        )
        
        # Specialists (lazy initialized)
        self._sql_specialist: Optional[SQLSpecialist] = None
        self._review_analyst: Optional[ReviewAnalyst] = None
        
        if not lazy_init:
            self._init_specialists()
        
        self.logger.thought(
            ThoughtType.REASONING,
            "OlistOrchestrator initialized",
            f"Lazy init: {lazy_init}"
        )
    
    def _init_specialists(self):
        """Initialize both specialist agents."""
        if self._sql_specialist is None:
            self._sql_specialist = SQLSpecialist(self.db_manager, self.settings)
        
        if self._review_analyst is None:
            self._review_analyst = ReviewAnalyst(self.db_manager, self.settings)
            self._review_analyst.build_index()
    
    @property
    def sql_specialist(self) -> SQLSpecialist:
        """Get or create SQL specialist."""
        if self._sql_specialist is None:
            self._sql_specialist = SQLSpecialist(self.db_manager, self.settings)
        return self._sql_specialist
    
    @property
    def review_analyst(self) -> ReviewAnalyst:
        """Get or create Review analyst."""
        if self._review_analyst is None:
            self._review_analyst = ReviewAnalyst(self.db_manager, self.settings)
            self._review_analyst.build_index()
        return self._review_analyst
    
    def classify_query(self, question: str) -> tuple[QueryType, str]:
        """
        Classify the user's question to determine routing.
        
        Args:
            question: User's natural language question
            
        Returns:
            Tuple of (QueryType, reasoning_explanation)
        """
        self.logger.thought(ThoughtType.ROUTING, "Classifying question...")
        
        prompt = ChatPromptTemplate.from_template(self.ROUTER_PROMPT)
        chain = prompt | self.router_llm | StrOutputParser()
        
        response = chain.invoke({"question": question})
        
        # Parse response
        lines = response.strip().split("\n")
        category_line = lines[0].strip().upper()
        reasoning = " ".join(lines[1:]).strip() if len(lines) > 1 else "No reasoning provided"
        
        # Map to QueryType
        if "SQL" in category_line:
            query_type = QueryType.SQL
        elif "RAG" in category_line:
            query_type = QueryType.RAG
        elif "HYBRID" in category_line:
            query_type = QueryType.HYBRID
        else:
            query_type = QueryType.UNKNOWN
        
        self.logger.thought(
            ThoughtType.ROUTING,
            f"Classified as: {query_type.value.upper()}",
            reasoning
        )
        
        return query_type, reasoning
    
    def _synthesize_hybrid(
        self,
        question: str,
        sql_answer: str,
        rag_answer: str
    ) -> str:
        """
        Synthesize SQL and RAG answers into a unified response.
        
        Args:
            question: Original question
            sql_answer: Answer from SQL specialist
            rag_answer: Answer from Review analyst
            
        Returns:
            Synthesized answer
        """
        self.logger.thought(ThoughtType.REASONING, "Synthesizing hybrid answer...")
        
        prompt = ChatPromptTemplate.from_template(self.HYBRID_SYNTHESIS_PROMPT)
        chain = prompt | self.router_llm | StrOutputParser()
        
        return chain.invoke({
            "question": question,
            "sql_answer": sql_answer,
            "rag_answer": rag_answer
        })
    
    def ask(self, question: str) -> OrchestratorResult:
        """
        Process a user question through the appropriate specialist(s).
        
        This is the main entry point for the orchestrator.
        
        Args:
            question: User's natural language question
            
        Returns:
            OrchestratorResult with complete analysis
        """
        self.logger.separator("═")
        self.logger.step(0, "OLIST AI ANALYST")
        self.logger.thought(ThoughtType.REASONING, "New question received:", question)
        
        # Classify the question
        query_type, reasoning = self.classify_query(question)
        
        result = OrchestratorResult(
            question=question,
            query_type=query_type,
            routing_reasoning=reasoning
        )
        
        try:
            if query_type == QueryType.SQL:
                # Route to SQL specialist
                self.logger.step(1, "Routing to SQL Specialist")
                result.sql_result = self.sql_specialist.query(question)
                result.final_answer = result.sql_result.answer
                result.success = result.sql_result.success
                
            elif query_type == QueryType.RAG:
                # Route to Review analyst
                self.logger.step(1, "Routing to Review Analyst")
                result.rag_result = self.review_analyst.analyze(question)
                result.final_answer = result.rag_result.answer
                result.success = result.rag_result.success
                
            elif query_type == QueryType.HYBRID:
                # Route to both and synthesize
                self.logger.step(1, "Routing to SQL Specialist")
                result.sql_result = self.sql_specialist.query(question)
                
                self.logger.step(2, "Routing to Review Analyst")
                result.rag_result = self.review_analyst.analyze(question)
                
                self.logger.step(3, "Synthesizing Results")
                if result.sql_result.success and result.rag_result.success:
                    result.final_answer = self._synthesize_hybrid(
                        question,
                        result.sql_result.answer or "",
                        result.rag_result.answer or ""
                    )
                else:
                    # Fall back to whichever succeeded
                    if result.sql_result.success:
                        result.final_answer = result.sql_result.answer
                    elif result.rag_result.success:
                        result.final_answer = result.rag_result.answer
                    else:
                        result.success = False
                        result.final_answer = "Both analyses failed."
            else:
                result.success = False
                result.final_answer = f"Could not classify question. Reasoning: {reasoning}"
        
        except Exception as e:
            result.success = False
            result.final_answer = f"Error processing question: {str(e)}"
            self.logger.error("Orchestrator failed", e)
        
        # Final summary
        self.logger.separator("═")
        self.logger.thought(
            ThoughtType.FINAL_ANSWER,
            f"Analysis Complete ({query_type.value.upper()})",
            result.final_answer[:500] if result.final_answer else "No answer"
        )
        
        return result
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        Get status of all system components.
        
        Returns:
            Dictionary with component status information
        """
        status = {
            "orchestrator": "ready",
            "database": {
                "path": str(self.db_manager.db_path),
                "tables": self.db_manager.get_table_names()
            },
            "llm": {
                "model": self.settings.ollama_model,
                "base_url": self.settings.ollama_base_url
            }
        }
        
        # Check specialists
        if self._sql_specialist:
            status["sql_specialist"] = "initialized"
        else:
            status["sql_specialist"] = "not_initialized (lazy)"
        
        if self._review_analyst:
            status["review_analyst"] = self._review_analyst.get_index_stats()
        else:
            status["review_analyst"] = "not_initialized (lazy)"
        
        return status

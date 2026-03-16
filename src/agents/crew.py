"""
CrewAI Crew for Olist E-commerce AI Analyst.
Defines agents, tasks, and the main crew for analyzing e-commerce data.
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum

from crewai import Agent, Task, Crew, Process
from crewai.llm import LLM

from .tools import ToolFactory
from ..core.database_manager import DatabaseManager
from ..core.config import Settings
from ..utils.logger import setup_logger, ThoughtType


class QueryType(Enum):
    """Classification of user queries."""
    SQL = "sql"
    RAG = "rag"
    HYBRID = "hybrid"
    UNKNOWN = "unknown"


@dataclass
class CrewResult:
    """
    Result from the Olist Crew execution.
    
    Attributes:
        question: Original user question
        query_type: How the question was classified
        routing_reasoning: Why this route was chosen
        final_answer: The final answer from the crew
        raw_output: Raw output from CrewAI
        success: Whether execution succeeded
        error: Error message if failed
    """
    question: str
    query_type: QueryType
    routing_reasoning: str = ""
    final_answer: Optional[str] = None
    raw_output: Optional[Any] = None
    success: bool = True
    error: Optional[str] = None


class OlistCrew:
    """
    Main CrewAI-based orchestrator for Olist e-commerce analysis.
    
    This class creates and manages a crew of AI agents that can:
    - Analyze database data using SQL queries
    - Analyze customer reviews using RAG
    - Combine both approaches for hybrid analysis
    
    Example:
        >>> crew = OlistCrew(db_manager, settings)
        >>> result = crew.analyze("What are the top selling products?")
        >>> print(result.final_answer)
    """
    
    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Optional[Settings] = None,
        lazy_init: bool = True
    ):
        """
        Initialize the Olist Crew.
        
        Args:
            db_manager: DatabaseManager instance
            settings: Configuration settings
            lazy_init: If True, delay tool/agent initialization until needed
        """
        self.db_manager = db_manager
        self.settings = settings or Settings()
        self.logger = setup_logger("OlistCrew")
        
        # Initialize LLM for CrewAI
        self.llm = LLM(
            model=f"ollama/{self.settings.ollama_model}",
            base_url=self.settings.ollama_base_url
        )
        
        # Tool factory (manages SQL and RAG tools)
        self.tool_factory = ToolFactory(db_manager, self.settings)
        
        # Agents (lazy initialized)
        self._router_agent: Optional[Agent] = None
        self._sql_agent: Optional[Agent] = None
        self._review_agent: Optional[Agent] = None
        self._synthesis_agent: Optional[Agent] = None
        
        if not lazy_init:
            self._init_agents()
        
        self.logger.thought(
            ThoughtType.REASONING,
            "OlistCrew initialized",
            f"LLM: {self.settings.ollama_model} | Lazy init: {lazy_init}"
        )
    
    def _init_agents(self):
        """Initialize all agents."""
        self._get_router_agent()
        self._get_sql_agent()
        self._get_review_agent()
        self._get_synthesis_agent()
    
    def _get_router_agent(self) -> Agent:
        """Get or create the router agent."""
        if self._router_agent is None:
            self._router_agent = Agent(
                role="Query Router",
                goal="Classify user questions and determine the best analysis approach",
                backstory="""You are an expert at understanding user questions about e-commerce data.
                You analyze each question to determine if it needs:
                - SQL: For numerical analysis, statistics, counts, rankings, trends
                - RAG: For customer sentiment, review analysis, complaints, feedback
                - HYBRID: When both data analysis AND customer sentiment are needed
                
                You are precise and always explain your routing decision.""",
                llm=self.llm,
                verbose=self.settings.verbose,
                allow_delegation=False
            )
        return self._router_agent
    
    def _get_sql_agent(self) -> Agent:
        """Get or create the SQL specialist agent."""
        if self._sql_agent is None:
            self._sql_agent = Agent(
                role="SQL Data Analyst",
                goal="Analyze e-commerce data by writing and executing SQL queries",
                backstory="""You are an expert SQL analyst specialized in e-commerce data.
                You work with the Olist Brazilian e-commerce database containing:
                - Orders, payments, and order items
                - Products and product categories
                - Customers and sellers
                - Reviews and ratings
                
                You ALWAYS:
                1. First check the database schema before writing queries
                2. Write clean, efficient SQL queries
                3. Explain your analysis methodology
                4. Present results in a clear, business-friendly format
                5. Use appropriate aggregations and JOINs
                
                For monetary values, use R$ format. For dates, use SQLite functions.""",
                llm=self.llm,
                tools=self.tool_factory.get_sql_tools(),
                verbose=self.settings.verbose,
                allow_delegation=False
            )
        return self._sql_agent
    
    def _get_review_agent(self) -> Agent:
        """Get or create the review analyst agent."""
        if self._review_agent is None:
            # Ensure vector index is built
            self.tool_factory._init_vectorstore()
            
            self._review_agent = Agent(
                role="Customer Review Analyst",
                goal="Analyze customer reviews to understand sentiment and feedback patterns",
                backstory="""You are an expert at analyzing customer reviews and feedback.
                You have access to thousands of Olist customer reviews indexed for semantic search.
                
                You ALWAYS:
                1. Search for relevant reviews based on the user's question
                2. Identify patterns and common themes
                3. Quote specific reviews when relevant
                4. Consider review scores (1-5) in your analysis
                5. Present balanced perspectives when reviews are mixed
                6. Highlight actionable insights from customer feedback
                
                You understand Portuguese and can analyze reviews in that language.""",
                llm=self.llm,
                tools=self.tool_factory.get_rag_tools(ensure_index=False),
                verbose=self.settings.verbose,
                allow_delegation=False
            )
        return self._review_agent
    
    def _get_synthesis_agent(self) -> Agent:
        """Get or create the synthesis agent for hybrid queries."""
        if self._synthesis_agent is None:
            self._synthesis_agent = Agent(
                role="Insights Synthesizer",
                goal="Combine data analysis and customer feedback into actionable insights",
                backstory="""You are a business analyst expert at combining quantitative data 
                with qualitative customer feedback.
                
                You ALWAYS:
                1. Present quantitative findings clearly
                2. Contextualize with customer sentiment
                3. Identify correlations between metrics and feedback
                4. Provide actionable business recommendations
                5. Structure your response for executive consumption""",
                llm=self.llm,
                verbose=self.settings.verbose,
                allow_delegation=False
            )
        return self._synthesis_agent
    
    def _classify_query(self, question: str) -> tuple[QueryType, str]:
        """
        Classify the user's question.
        
        Args:
            question: User's question
            
        Returns:
            Tuple of (QueryType, reasoning)
        """
        self.logger.thought(ThoughtType.ROUTING, "Classifying question...")
        
        classification_task = Task(
            description=f"""Classify the following user question into ONE category:

**SQL** - For questions about:
- Numbers, counts, totals, averages, statistics
- Rankings (top/bottom products, sellers, etc.)
- Time-based trends and comparisons
- Revenue, sales, order data
- Product categories, seller performance metrics

**RAG** - For questions about:
- Customer opinions and sentiment
- What customers say/think/feel
- Review analysis and complaints
- Qualitative feedback patterns
- Specific review content

**HYBRID** - When the question needs BOTH:
- Statistics + customer sentiment
- Data analysis + review context

## Question:
{question}

## Your Response:
Respond with ONLY the category name (SQL, RAG, or HYBRID) on the first line.
On the second line, briefly explain why (1-2 sentences).""",
            expected_output="Category classification with brief reasoning",
            agent=self._get_router_agent()
        )
        
        # Execute classification
        crew = Crew(
            agents=[self._get_router_agent()],
            tasks=[classification_task],
            process=Process.sequential,
            verbose=False
        )
        
        result = crew.kickoff()
        response = str(result).strip()
        
        # Parse response
        lines = response.split("\n")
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
    
    def _run_sql_analysis(self, question: str) -> str:
        """Run SQL-based analysis."""
        self.logger.step(1, "Running SQL Analysis")
        
        task = Task(
            description=f"""Analyze the following question about Olist e-commerce data:

## Question:
{question}

## Instructions:
1. First, use the get_database_schema tool to understand the available tables
2. Write and execute appropriate SQL queries using the execute_sql_query tool
3. Analyze the results and provide a clear, comprehensive answer
4. Include relevant statistics and format numbers appropriately

Provide a complete analysis with your findings.""",
            expected_output="A comprehensive analysis answering the user's question with data-backed insights",
            agent=self._get_sql_agent()
        )
        
        crew = Crew(
            agents=[self._get_sql_agent()],
            tasks=[task],
            process=Process.sequential,
            verbose=self.settings.verbose
        )
        
        result = crew.kickoff()
        return str(result)
    
    def _run_rag_analysis(self, question: str) -> str:
        """Run RAG-based review analysis."""
        self.logger.step(1, "Running Review Analysis")
        
        task = Task(
            description=f"""Analyze customer reviews to answer the following question:

## Question:
{question}

## Instructions:
1. Use the search_customer_reviews tool to find relevant reviews
2. Analyze the retrieved reviews for patterns and themes
3. Quote specific reviews when relevant
4. Consider review scores in your analysis
5. Provide balanced perspectives if reviews are mixed

Provide a comprehensive analysis based on customer feedback.""",
            expected_output="A comprehensive analysis of customer reviews answering the user's question",
            agent=self._get_review_agent()
        )
        
        crew = Crew(
            agents=[self._get_review_agent()],
            tasks=[task],
            process=Process.sequential,
            verbose=self.settings.verbose
        )
        
        result = crew.kickoff()
        return str(result)
    
    def _run_hybrid_analysis(self, question: str) -> str:
        """Run hybrid analysis combining SQL and RAG."""
        self.logger.step(1, "Running SQL Analysis (Part 1 of Hybrid)")
        
        sql_task = Task(
            description=f"""Analyze the data aspect of this question:

## Question:
{question}

Focus on: statistics, numbers, rankings, and quantitative insights.
Use the database tools to get relevant data.""",
            expected_output="Quantitative analysis with data-backed findings",
            agent=self._get_sql_agent()
        )
        
        self.logger.step(2, "Running Review Analysis (Part 2 of Hybrid)")
        
        rag_task = Task(
            description=f"""Analyze customer reviews related to this question:

## Question:
{question}

Focus on: customer sentiment, complaints, feedback patterns.
Search for relevant reviews and identify themes.""",
            expected_output="Qualitative analysis of customer sentiment and feedback",
            agent=self._get_review_agent()
        )
        
        self.logger.step(3, "Synthesizing Results")
        
        synthesis_task = Task(
            description=f"""Synthesize the SQL analysis and review analysis into a comprehensive answer.

## Original Question:
{question}

## Your Task:
1. Combine quantitative data with qualitative customer feedback
2. Identify correlations between metrics and sentiment
3. Provide actionable business insights
4. Structure the response clearly

Create a unified, executive-ready analysis.""",
            expected_output="A comprehensive synthesis combining data analysis with customer insights",
            agent=self._get_synthesis_agent(),
            context=[sql_task, rag_task]
        )
        
        crew = Crew(
            agents=[
                self._get_sql_agent(),
                self._get_review_agent(),
                self._get_synthesis_agent()
            ],
            tasks=[sql_task, rag_task, synthesis_task],
            process=Process.sequential,
            verbose=self.settings.verbose
        )
        
        result = crew.kickoff()
        return str(result)
    
    def analyze(self, question: str) -> CrewResult:
        """
        Analyze a user question using the appropriate crew members.
        
        This is the main entry point for the crew.
        
        Args:
            question: User's natural language question
            
        Returns:
            CrewResult with the analysis
        """
        self.logger.separator("═")
        self.logger.step(0, "OLIST AI ANALYST (CrewAI)")
        self.logger.thought(ThoughtType.REASONING, "New question received:", question)
        
        # Classify the question
        query_type, reasoning = self._classify_query(question)
        
        result = CrewResult(
            question=question,
            query_type=query_type,
            routing_reasoning=reasoning
        )
        
        try:
            if query_type == QueryType.SQL:
                result.final_answer = self._run_sql_analysis(question)
                
            elif query_type == QueryType.RAG:
                result.final_answer = self._run_rag_analysis(question)
                
            elif query_type == QueryType.HYBRID:
                result.final_answer = self._run_hybrid_analysis(question)
                
            else:
                result.success = False
                result.final_answer = f"Could not classify question. Reasoning: {reasoning}"
        
        except Exception as e:
            result.success = False
            result.error = str(e)
            result.final_answer = f"Error processing question: {str(e)}"
            self.logger.error("Crew execution failed", e)
        
        # Final summary
        self.logger.separator("═")
        self.logger.thought(
            ThoughtType.FINAL_ANSWER,
            f"Analysis Complete ({query_type.value.upper()})",
            result.final_answer[:500] if result.final_answer else "No answer"
        )
        
        return result
    
    def build_index(self, force_rebuild: bool = False) -> int:
        """Build or rebuild the RAG vector index."""
        return self.tool_factory.build_index(force_rebuild=force_rebuild)
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get status of all system components."""
        status = {
            "crew": "ready",
            "framework": "CrewAI",
            "database": {
                "path": str(self.db_manager.db_path),
                "tables": self.db_manager.get_table_names()
            },
            "llm": {
                "model": self.settings.ollama_model,
                "base_url": self.settings.ollama_base_url
            },
            "agents": {
                "router": "initialized" if self._router_agent else "lazy",
                "sql_analyst": "initialized" if self._sql_agent else "lazy",
                "review_analyst": "initialized" if self._review_agent else "lazy",
                "synthesizer": "initialized" if self._synthesis_agent else "lazy"
            },
            "vector_index": self.tool_factory.get_index_stats()
        }
        
        return status

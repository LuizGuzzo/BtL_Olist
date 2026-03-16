"""
SQL Specialist Agent for the Olist AI System.
Uses LangChain's create_sql_agent for natural language to SQL conversion.
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from ..core.database_manager import DatabaseManager
from ..core.config import Settings
from ..utils.logger import setup_logger, ThoughtType


@dataclass
class SQLResult:
    """
    Structured result from SQL agent execution.
    
    Attributes:
        question: Original user question
        sql_query: Generated SQL query (if any)
        raw_result: Raw query result
        answer: Natural language answer
        intermediate_steps: Agent reasoning steps for auditability
        success: Whether the query executed successfully
        error: Error message if failed
    """
    question: str
    sql_query: Optional[str] = None
    raw_result: Optional[Any] = None
    answer: Optional[str] = None
    intermediate_steps: Optional[List[Any]] = None
    success: bool = True
    error: Optional[str] = None


class SQLSpecialist:
    """
    SQL Specialist Agent that converts natural language questions
    to SQL queries and executes them against the Olist database.
    
    This agent is designed for auditability with:
    - Verbose logging of reasoning steps
    - Capture of intermediate_steps for Chain-of-Thought visibility
    - Custom prompts optimized for e-commerce analytics
    
    Example:
        >>> db_manager = DatabaseManager(Path("dataset/olist.db"))
        >>> sql_agent = SQLSpecialist(db_manager, settings)
        >>> result = sql_agent.query("What are the top 5 selling products?")
        >>> print(result.sql_query)
        >>> print(result.answer)
    """
    
    SYSTEM_PROMPT = """You are an expert SQL analyst for Olist, a Brazilian e-commerce platform.
Your role is to analyze e-commerce data and provide accurate, insightful answers.

## Database Context:
{schema_info}

{relationships}

## Guidelines:
1. ALWAYS use exact column names from the schema - never guess column names
2. For monetary values, format results as currency (R$)
3. For dates, use appropriate date functions for SQLite
4. Limit results to reasonable amounts (use LIMIT) unless asked for all
5. When calculating metrics, explain your methodology
6. If the question is ambiguous, state your assumptions
7. Double-check your SQL syntax before executing

## Common Patterns:
- Join orders with order_items for sales analysis
- Use order_reviews for customer satisfaction metrics
- Calculate delivery time as: julianday(order_delivered_timestamp) - julianday(order_purchase_timestamp)
- Revenue = SUM(price + freight_value) from order_items

Think step by step and show your reasoning."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        settings: Optional[Settings] = None
    ):
        """
        Initialize the SQL Specialist agent.
        
        Args:
            db_manager: DatabaseManager instance for database access
            settings: Configuration settings (uses defaults if not provided)
        """
        self.db_manager = db_manager
        self.settings = settings or Settings()
        self.logger = setup_logger("SQLSpecialist")
        
        # Initialize LLM
        self.llm = ChatOllama(
            model=self.settings.ollama_model,
            base_url=self.settings.ollama_base_url,
            temperature=0,  # Deterministic for SQL generation
        )
        
        # Create the SQL agent
        self._agent = self._create_agent()
        
        self.logger.thought(
            ThoughtType.REASONING,
            "SQLSpecialist initialized",
            f"Model: {self.settings.ollama_model}"
        )
    
    def _create_agent(self):
        """
        Create the LangChain SQL agent with custom configuration.
        
        Returns:
            Configured SQL agent executor
        """
        # Get LangChain database wrapper
        db = self.db_manager.get_langchain_db()
        
        # Create the agent with simpler configuration
        # Note: Using openai-tools agent type for better compatibility
        agent = create_sql_agent(
            llm=self.llm,
            db=db,
            agent_type="tool-calling",
            verbose=self.settings.verbose,
            return_intermediate_steps=self.settings.return_intermediate_steps,
            max_iterations=self.settings.max_iterations,
            handle_parsing_errors=True,
        )
        
        return agent
    
    def query(self, question: str) -> SQLResult:
        """
        Process a natural language question and return SQL analysis.
        
        This method:
        1. Sends the question to the SQL agent
        2. Captures all intermediate reasoning steps
        3. Extracts the generated SQL query
        4. Returns a structured result for auditability
        
        Args:
            question: Natural language question about the data
            
        Returns:
            SQLResult with query, answer, and reasoning steps
        """
        self.logger.separator()
        self.logger.step(1, "Processing SQL Question")
        self.logger.thought(ThoughtType.REASONING, "Received question:", question)
        
        result = SQLResult(question=question)
        
        try:
            # Execute the agent
            self.logger.thought(ThoughtType.SQL_GENERATION, "Agent thinking...")
            
            response = self._agent.invoke({"input": question})
            
            # Extract answer
            result.answer = response.get("output", "No answer generated")
            
            # Extract intermediate steps for auditability
            if "intermediate_steps" in response:
                result.intermediate_steps = response["intermediate_steps"]
                result.sql_query = self._extract_sql_from_steps(response["intermediate_steps"])
            
            # Log the results
            if result.sql_query:
                self.logger.sql(result.sql_query)
            
            self.logger.thought(
                ThoughtType.FINAL_ANSWER,
                "Analysis complete",
                result.answer[:500] if result.answer else "No answer"
            )
            
        except Exception as e:
            result.success = False
            result.error = str(e)
            self.logger.error(f"Query failed: {question}", e)
        
        return result
    
    def _extract_sql_from_steps(self, steps: List[Any]) -> Optional[str]:
        """
        Extract SQL queries from agent intermediate steps.
        
        Args:
            steps: List of (AgentAction, observation) tuples
            
        Returns:
            Last SQL query executed, or None
        """
        sql_queries = []
        
        for step in steps:
            if hasattr(step, '__len__') and len(step) >= 2:
                action = step[0]
                if hasattr(action, 'tool') and 'sql' in action.tool.lower():
                    if hasattr(action, 'tool_input'):
                        # Extract SQL from tool input
                        tool_input = action.tool_input
                        if isinstance(tool_input, dict):
                            query = tool_input.get('query', tool_input.get('input', ''))
                        else:
                            query = str(tool_input)
                        
                        if query and 'SELECT' in query.upper():
                            sql_queries.append(query)
        
        return sql_queries[-1] if sql_queries else None
    
    def get_reasoning_trace(self, result: SQLResult) -> str:
        """
        Format the agent's reasoning steps into a readable trace.
        
        Useful for portfolio demonstration of Chain-of-Thought.
        
        Args:
            result: SQLResult from a query execution
            
        Returns:
            Formatted string showing the agent's reasoning
        """
        if not result.intermediate_steps:
            return "No reasoning trace available"
        
        trace_parts = ["=" * 60, "AGENT REASONING TRACE", "=" * 60]
        
        for i, step in enumerate(result.intermediate_steps, 1):
            if hasattr(step, '__len__') and len(step) >= 2:
                action, observation = step[0], step[1]
                
                trace_parts.append(f"\n--- Step {i} ---")
                
                if hasattr(action, 'tool'):
                    trace_parts.append(f"Tool: {action.tool}")
                
                if hasattr(action, 'tool_input'):
                    trace_parts.append(f"Input: {action.tool_input}")
                
                if hasattr(action, 'log'):
                    trace_parts.append(f"Thought: {action.log}")
                
                # Truncate long observations
                obs_str = str(observation)
                if len(obs_str) > 500:
                    obs_str = obs_str[:500] + "..."
                trace_parts.append(f"Observation: {obs_str}")
        
        trace_parts.append("\n" + "=" * 60)
        return "\n".join(trace_parts)
    
    def test_connection(self) -> bool:
        """
        Test that the agent can connect and query the database.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            result = self.query("How many orders are in the database?")
            return result.success
        except Exception as e:
            self.logger.error("Connection test failed", e)
            return False

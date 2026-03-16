"""
Olist E-commerce AI Analyst
===========================

Main entry point for the AI-powered e-commerce analytics system.
Uses local Qwen2.5:32b-instruct model via Ollama.

Usage:
    python main.py                    # Interactive mode
    python main.py --test             # Run test queries
    python main.py --status           # Check system status
    python main.py --build-index      # Build/rebuild RAG index
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

from src.core.config import Settings
from src.core.database_manager import DatabaseManager
from src.agents.crew import OlistCrew
from src.utils.logger import setup_logger, ThoughtType


def print_banner():
    """Print application banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║   🛒  OLIST E-COMMERCE AI ANALYST                           ║
    ║                                                              ║
    ║   Powered by: CrewAI + Qwen2.5:32b-instruct (Ollama)         ║
    ║   Database: SQLite | Vector Store: ChromaDB                  ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)


def run_test_queries(crew: OlistCrew, export_results: bool = False):
    """Run a set of test queries to demonstrate capabilities."""
    logger = setup_logger("TestRunner")
    
    test_queries = [
        # SQL queries
        ("SQL", "Quantos pedidos existem no banco de dados?"),
        ("SQL", "Quais são as 5 categorias de produtos mais vendidas?"),
        
        # RAG queries
        ("RAG", "Quais são as principais reclamações dos clientes?"),
        ("RAG", "O que os clientes falam sobre atraso na entrega?"),
        
        # Hybrid query
        ("HYBRID", "Quais categorias têm mais reclamações e qual o volume de vendas delas?"),
    ]
    
    print("\n" + "=" * 70)
    print("RUNNING TEST QUERIES (CrewAI)")
    print("=" * 70)
    
    test_results = []
    
    for expected_type, query in test_queries:
        print(f"\n{'─' * 70}")
        print(f"📝 Query (Expected: {expected_type}): {query}")
        print("─" * 70)
        
        start_time = datetime.now()
        result = crew.analyze(query)
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print(f"\n✅ Classification: {result.query_type.value.upper()}")
        print(f"📊 Routing Reason: {result.routing_reasoning}")
        print(f"⏱️ Duration: {duration:.2f}s")
        print(f"\n💬 Answer:\n{result.final_answer}")
        
        if not result.success:
            print(f"⚠️ Query had issues - check logs above")
        
        # Store result for export
        if export_results:
            test_results.append({
                "timestamp": start_time.isoformat(),
                "expected_type": expected_type,
                "actual_type": result.query_type.value,
                "query": query,
                "routing_reasoning": result.routing_reasoning,
                "answer": result.final_answer,
                "success": result.success,
                "duration_seconds": duration,
                "error": result.error
            })
        
        print("\n" + "=" * 70)
        input("Press Enter for next query...")
    
    # Export results if requested
    if export_results and test_results:
        export_path = Path("test_results")
        export_path.mkdir(exist_ok=True)
        
        filename = f"test_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = export_path / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                "test_run": datetime.now().isoformat(),
                "total_queries": len(test_results),
                "results": test_results
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Test results exported to: {filepath}")


def interactive_mode(crew: OlistCrew):
    """Run interactive query mode."""
    print("\n📊 Interactive Mode (CrewAI) - Type your questions (or 'quit' to exit)")
    print("─" * 60)
    
    example_queries = [
        "Quantos pedidos foram feitos em 2018?",
        "Qual o ticket médio por categoria de produto?",
        "O que os clientes reclamam sobre eletrônicos?",
        "Quais vendedores têm mais avaliações negativas?",
    ]
    
    print("\n💡 Example queries:")
    for q in example_queries:
        print(f"   • {q}")
    print()
    
    while True:
        try:
            question = input("\n🔍 Your question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q', 'sair']:
                print("\n👋 Goodbye!")
                break
            
            if not question:
                continue
            
            result = crew.analyze(question)
            
            print(f"\n{'═' * 60}")
            print(f"📌 Route: {result.query_type.value.upper()}")
            print(f"💭 Reasoning: {result.routing_reasoning}")
            print(f"{'═' * 60}")
            print(f"\n💬 Answer:\n{result.final_answer}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Olist E-commerce AI Analyst",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--test", 
        action="store_true", 
        help="Run test queries"
    )
    parser.add_argument(
        "--status", 
        action="store_true", 
        help="Show system status"
    )
    parser.add_argument(
        "--build-index", 
        action="store_true", 
        help="Build/rebuild the RAG vector index"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Run a single query and exit"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Enable detailed tracing (saves to traces/ directory)"
    )
    parser.add_argument(
        "--export-results",
        action="store_true",
        help="Export test results to JSON file (use with --test)"
    )
    
    args = parser.parse_args()
    
    print_banner()
    
    # Initialize system
    logger = setup_logger("Main")
    logger.thought(ThoughtType.REASONING, "Initializing Olist AI Analyst...")
    
    try:
        # Load settings
        settings = Settings()
        
        # Enable tracing if requested
        if args.trace:
            settings.enable_tracing = True
            settings.verbose = True  # Force verbose mode for tracing
            print("\n🔍 Detailed tracing ENABLED - logs will be saved to traces/ directory")
            print("   CrewAI verbose mode: ON")
            print()
        
        # Initialize database manager
        db_path = Path(__file__).parent / "dataset" / "olist.db"
        db_manager = DatabaseManager(db_path)
        
        logger.thought(
            ThoughtType.REASONING, 
            "Database connected",
            f"Tables: {', '.join(db_manager.get_table_names())}"
        )
        
        # Initialize CrewAI crew
        crew = OlistCrew(
            db_manager=db_manager,
            settings=settings,
            lazy_init=True  # Don't load agents until needed
        )
        
        # Handle commands
        if args.status:
            print("\n📊 System Status (CrewAI):")
            status = crew.get_system_status()
            for key, value in status.items():
                print(f"  {key}: {value}")
            return
        
        if args.build_index:
            print("\n🔄 Building RAG index...")
            count = crew.build_index(force_rebuild=True)
            print(f"✅ Indexed {count} reviews")
            return
        
        if args.query:
            result = crew.analyze(args.query)
            print(f"\n💬 Answer:\n{result.final_answer}")
            return
        
        if args.test:
            run_test_queries(crew, export_results=args.export_results)
            return
        
        # Default: interactive mode
        interactive_mode(crew)
        
    except FileNotFoundError as e:
        logger.error(f"Database not found: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Initialization failed: {e}", e)
        sys.exit(1)


if __name__ == "__main__":
    main()

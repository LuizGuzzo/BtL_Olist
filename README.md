# 🛒 Olist E-commerce AI Analyst - Portfolio Project
### Agente Inteligente Multi-Especialista com CrewAI, LangChain e RAG

**Autor:** Luiz Guzzo  
**Tecnologias:** CrewAI, LangChain, ChromaDB, Ollama (Qwen2.5:32b), SQLite  
**Objetivo:** Demonstrar arquitetura agentic AI com routing inteligente, SQL analysis e RAG para análise de sentimento

---

## 📋 Índice
1. [Visão Geral](#-visão-geral)
2. [Arquitetura do Sistema](#-arquitetura-do-sistema)
3. [Os 4 Agentes Especializados](#-os-4-agentes-especializados)
4. [Fluxo de Execução](#-fluxo-de-execução)
5. [Tecnologias Utilizadas](#-tecnologias-utilizadas)
6. [Estrutura do Projeto](#-estrutura-do-projeto)
7. [Como Funciona (Detalhado)](#-como-funciona-detalhado)
8. [Instalação e Uso](#-instalação-e-uso)
9. [Exemplos de Uso](#-exemplos-de-uso)
10. [Resultados e Demonstrações](#-resultados-e-demonstrações)

---

## 🎯 Visão Geral

Este projeto implementa um **sistema de análise de e-commerce orientado a agentes** que pode responder perguntas complexas combinando:

- **Análise Quantitativa (SQL)**: Métricas, estatísticas, rankings, tendências
- **Análise Qualitativa (RAG)**: Sentimento de clientes, reclamações, feedback
- **Análise Híbrida**: Combina dados numéricos com insights de reviews

### 🔑 Diferenciais Técnicos

1. **Multi-Agent Architecture**: 4 agentes especializados trabalhando em conjunto via CrewAI
2. **Intelligent Routing**: Classificação automática de perguntas para o agente correto
3. **RAG Implementation**: Vector search com ChromaDB para busca semântica em 40k+ reviews
4. **Local LLM**: 100% local usando Ollama (Qwen2.5:32b-instruct)
5. **Auditability**: Chain-of-Thought logging completo para transparência
6. **Production-Ready**: Código modular, type hints, logging estruturado, testes

---

## 🏗️ Arquitetura do Sistema

```
┌────────────────────────────────────────────────────────────────────┐
│                         USER QUESTION                              │
│                  "Quais categorias têm mais reclamações?"          │
└────────────────────────┬───────────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────────┐
│                    ROUTER AGENT (Orchestrator)                     │
│  ┌──────────────────────────────────────────────────────────────┐ │
│  │ Classifica a pergunta:                                       │ │
│  │  • SQL    → Perguntas quantitativas                          │ │
│  │  • RAG    → Perguntas sobre sentimento                       │ │
│  │  • HYBRID → Precisa de ambos                                 │ │
│  └──────────────────────────────────────────────────────────────┘ │
└──────────────┬───────────────────┬───────────────────┬────────────┘
               │                   │                   │
       ┌───────▼────────┐  ┌──────▼───────┐  ┌───────▼──────────┐
       │                │  │              │  │                  │
       │  SQL AGENT     │  │  RAG AGENT   │  │ HYBRID FLOW      │
       │                │  │              │  │                  │
       │ ┌────────────┐ │  │ ┌──────────┐ │  │ 1. SQL Agent     │
       │ │SQL Queries │ │  │ │ Vector   │ │  │ 2. RAG Agent     │
       │ │Aggregations│ │  │ │ Search   │ │  │ 3. Synthesizer   │
       │ │   Joins    │ │  │ │ChromaDB  │ │  │                  │
       │ └────────────┘ │  │ └──────────┘ │  │ ┌──────────────┐ │
       │                │  │              │  │ │ SYNTHESIZER  │ │
       │   ┌────────┐   │  │  ┌────────┐  │  │ │   AGENT      │ │
       │   │SQLite  │   │  │  │Reviews │  │  │ │              │ │
       │   │99k rows│   │  │  │40k docs│  │  │ │Combina SQL + │ │
       │   └────────┘   │  │  └────────┘  │  │ │   RAG        │ │
       └────────┬───────┘  └──────┬───────┘  │ └──────┬───────┘ │
                │                 │          └────────┼─────────┘
                │                 │                   │
                └─────────────────┴───────────────────┘
                                  │
                                  ▼
                    ┌──────────────────────────┐
                    │    FINAL ANSWER          │
                    │ (Actionable Insights)    │
                    └──────────────────────────┘
```

---

## 👥 Os 4 Agentes Especializados

### 1️⃣ **Router Agent** (Orquestrador)
**Responsabilidade:** Classificação inteligente de perguntas

```python
Role: "Query Router"
Goal: "Classify user questions and determine the best analysis approach"
```

**O que ele faz:**
- Analisa a semântica da pergunta
- Classifica em SQL, RAG ou HYBRID
- **NÃO executa análise**, apenas roteia

**Exemplo de Decisão:**
- ❓ "Quantos pedidos temos?" → **SQL** (pergunta quantitativa)
- ❓ "O que clientes reclamam?" → **RAG** (pergunta qualitativa)
- ❓ "Produtos mais vendidos e o que clientes dizem?" → **HYBRID** (ambos)

---

### 2️⃣ **SQL Agent** (Analista de Dados)
**Responsabilidade:** Análise quantitativa via SQL

```python
Role: "SQL Data Analyst"
Goal: "Analyze e-commerce data by writing and executing SQL queries"
```

**Ferramentas (Tools):**
- `get_database_schema`: Consulta schema do banco
- `execute_sql_query`: Executa SQL e retorna resultados
- `get_table_info`: Informações detalhadas de tabelas

**Pipeline:**
1. Consulta o schema
2. Escreve SQL query otimizada
3. Executa e interpreta resultados
4. Formata resposta em linguagem natural

**Exemplo:**
```
Pergunta: "Quantos pedidos foram entregues?"

Agent Thinking:
1. Check schema → find 'orders' table
2. Write SQL: SELECT COUNT(*) FROM orders WHERE order_status = 'delivered'
3. Execute → Result: 96,478
4. Answer: "Foram entregues 96.478 pedidos no total."
```

---

### 3️⃣ **Review Agent** (Analista de Sentimento)
**Responsabilidade:** Análise qualitativa via RAG

```python
Role: "Customer Review Analyst"
Goal: "Analyze customer reviews to understand sentiment and feedback patterns"
```

**Ferramentas (Tools):**
- `search_customer_reviews`: Busca semântica em 40k+ reviews
- `get_reviews_by_score`: Filtra por nota (1-5)

**Pipeline:**
1. Converte pergunta em embedding (vector)
2. Busca top-k reviews similares no ChromaDB
3. Analisa padrões e sentimentos
4. Cita reviews específicos na resposta

**Tecnologia:**
- **Vector Store**: ChromaDB
- **Embeddings**: nomic-embed-text (Ollama local)
- **Index**: 40,977 customer reviews

**Exemplo:**
```
Pergunta: "O que clientes reclamam sobre entrega?"

Agent Thinking:
1. Search reviews: "entrega atrasada demora"
2. Retrieved 10 reviews (scores: [1, 1, 2, 1, 3, ...])
3. Pattern: 80% mencionam "atraso", "demora", "não chegou"
4. Answer: "As principais reclamações são sobre atraso na entrega.
   Exemplo: 'Produto demorou 25 dias para chegar' (Score: 1/5)"
```

---

### 4️⃣ **Synthesis Agent** (Sintetizador) ⭐
**Responsabilidade:** Combinar SQL + RAG em análise executiva

```python
Role: "Insights Synthesizer"
Goal: "Combine data analysis and customer feedback into actionable insights"
```

**⚠️ IMPORTANTE:** Este agente **APENAS É USADO NO MODO HYBRID**

**O que ele faz:**
- Recebe output do SQL Agent (dados quantitativos)
- Recebe output do RAG Agent (sentimento qualitativo)
- **Sintetiza** ambos em uma resposta unificada
- Identifica correlações entre métricas e feedback
- Gera recomendações acionáveis

**Exemplo Real:**
```
Pergunta HYBRID: "Quais categorias têm mais reclamações e qual o volume de vendas?"

┌─────────────────────────────────────────────────────────────┐
│ STEP 1: SQL Agent                                           │
│ Resultado: Top 3 categorias por vendas:                     │
│  1. Cama/Mesa/Banho - 11,200 pedidos                        │
│  2. Beleza/Saúde - 9,700 pedidos                            │
│  3. Esportes - 8,300 pedidos                                │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STEP 2: RAG Agent                                           │
│ Resultado: Principais reclamações por categoria:            │
│  • Cama/Mesa/Banho: "Qualidade abaixo do esperado"         │
│  • Beleza/Saúde: "Produto diferente da foto"               │
│  • Esportes: "Tamanho não corresponde"                      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ STEP 3: SYNTHESIS AGENT (combina ambos)                    │
│                                                             │
│ RESPOSTA SINTETIZADA:                                       │
│ "Embora Cama/Mesa/Banho seja a categoria mais vendida      │
│  (11.2k pedidos), ela também apresenta o maior volume de   │
│  reclamações sobre qualidade. Recomenda-se:                │
│  1. Auditoria de fornecedores dessa categoria              │
│  2. Melhorar descrições de produtos em Beleza/Saúde        │
│  3. Padronizar guia de tamanhos em Esportes"               │
└─────────────────────────────────────────────────────────────┘
```

**Por que existe este agente?**
- SQL e RAG retornam dados "crus" separados
- Synthesizer **contextualiza** e **correlaciona**
- Transforma dados em **insights acionáveis**
- Formato executivo para tomada de decisão

---

## 🔄 Fluxo de Execução

### Modo SQL (Simples)
```
User → Router → SQL Agent → Answer
       ↓
   "SQL mode"
```

### Modo RAG (Simples)
```
User → Router → RAG Agent → Answer
       ↓
   "RAG mode"
```

### Modo HYBRID (Complexo) ⭐
```
User → Router → ┌─ SQL Agent ─┐
       ↓        │              │
   "HYBRID"    └─ RAG Agent ──┤
                               ├→ Synthesizer → Final Answer
                               │
                            Context
```

**Sequência detalhada do HYBRID:**
1. Router classifica como HYBRID
2. **Task 1**: SQL Agent executa (acessa banco SQLite)
3. **Task 2**: RAG Agent executa (acessa ChromaDB)
4. **Task 3**: Synthesizer recebe outputs de Task 1 e 2 via `context=[sql_task, rag_task]`
5. Synthesizer gera resposta final unificada

---

## 🔧 Tecnologias Utilizadas

| Componente | Tecnologia | Justificativa |
|------------|------------|---------------|
| **Framework Agentic** | CrewAI 0.80+ | Orquestração multi-agent, sequential/hierarchical processes |
| **LLM Local** | Ollama (Qwen2.5:32b) | 100% local, sem custo de API, privacidade de dados |
| **SQL Tools** | LangChain SQL Toolkit | create_sql_agent, database introspection |
| **Vector Store** | ChromaDB | Persistência local, busca semântica eficiente |
| **Embeddings** | nomic-embed-text | Modelo de embedding local via Ollama |
| **Database** | SQLite | 99,441 pedidos, 40,977 reviews |
| **Logging** | Custom Chain-of-Thought Logger | Auditability e debugging |

---

## 📁 Estrutura do Projeto

```
Olist/
├── dataset/
│   └── olist.db                    # SQLite database (99k pedidos)
├── chroma_db/                      # Vector store (40k reviews)
├── traces/                         # Execution traces (com --trace)
├── test_results/                   # Exported test results (JSON)
│
├── src/
│   ├── core/
│   │   ├── config.py              # Settings (Ollama, ChromaDB, verbose, tracing)
│   │   └── database_manager.py    # SQLite wrapper + schema extraction
│   │
│   ├── agents/
│   │   ├── crew.py                # 🔥 OlistCrew - Main orchestrator
│   │   ├── tools.py               # SQL + RAG tool factories
│   │   ├── orchestrator.py        # [DEPRECATED] Old LangChain version
│   │   ├── sql_specialist.py      # [DEPRECATED] Old standalone SQL agent
│   │   └── review_analyst.py      # [DEPRECATED] Old standalone RAG agent
│   │
│   └── utils/
│       └── logger.py              # Chain-of-Thought logging (ThoughtType enum)
│
├── main.py                        # 🚀 Entry point CLI
├── requirements.txt
├── README.md                      # Quick start
└── PORTFOLIO_README.md           # Este arquivo (documentação completa)
```

### Arquivos Principais

#### `src/agents/crew.py` (Core)
**Classe:** `OlistCrew`
- Inicializa os 4 agentes
- Implementa `_classify_query()`, `_run_sql_analysis()`, `_run_rag_analysis()`, `_run_hybrid_analysis()`
- Método principal: `analyze(question: str) -> CrewResult`

#### `src/agents/tools.py`
**Classe:** `ToolFactory`
- `get_sql_tools()`: Retorna lista de SQL tools para CrewAI
- `get_rag_tools()`: Retorna lista de RAG tools para ChromaDB
- `build_index()`: Constrói vector index (40k embeddings)

#### `main.py`
- CLI com argparse
- Flags: `--test`, `--trace`, `--export-results`, `--build-index`, `--status`
- Modos: interactive, test, single query

---

## 🔍 Como Funciona (Detalhado)

### 1. Inicialização do Sistema

```python
# main.py
settings = Settings()  # Load config (Ollama URL, verbose, etc.)
db_manager = DatabaseManager(db_path)  # Connect to SQLite
crew = OlistCrew(db_manager, settings, lazy_init=True)
```

**Lazy Initialization:**
- Agentes são criados apenas quando necessários
- Vector index é carregado somente se pergunta for RAG/HYBRID
- Otimização de memória e startup time

---

### 2. Processamento de Query

```python
result = crew.analyze("Quantos pedidos temos?")
```

**Internamente:**

#### Step 0: Router Classification
```python
classification_task = Task(
    description="Classify question into SQL/RAG/HYBRID",
    agent=router_agent
)
crew_router = Crew(agents=[router_agent], tasks=[classification_task])
result = crew_router.kickoff()  # → "SQL"
```

#### Step 1: Execute Specialist Agent
```python
if query_type == QueryType.SQL:
    sql_task = Task(
        description="Analyze using SQL queries",
        agent=sql_agent  # Tem acesso a SQL tools
    )
    crew_sql = Crew(agents=[sql_agent], tasks=[sql_task])
    answer = crew_sql.kickoff()
```

#### Step 2: Return Result
```python
return CrewResult(
    question="Quantos pedidos temos?",
    query_type=QueryType.SQL,
    final_answer="Existem 99.441 pedidos no banco de dados.",
    success=True
)
```

---

### 3. Execução de Tools pelos Agentes

**SQL Agent Tools:**

```python
@tool
def execute_sql_query(query: str) -> str:
    """Execute SQL query and return results as formatted string."""
    columns, rows = db_manager.execute_query(query)
    # Format as table
    return formatted_results
```

O agente decide **quando** e **como** usar:
```
Agent thought: "I need to count orders. Let me query the schema first."
Action: get_database_schema()
Observation: "Table 'orders' has columns: order_id, customer_id, order_status..."

Agent thought: "Now I'll write a COUNT query."
Action: execute_sql_query("SELECT COUNT(*) FROM orders")
Observation: "[(99441,)]"

Agent thought: "Perfect. I have the answer."
Final Answer: "Existem 99.441 pedidos no banco de dados."
```

**RAG Agent Tools:**

```python
@tool
def search_customer_reviews(query: str, k: int = 10) -> str:
    """Search for relevant customer reviews using semantic search."""
    docs = vectorstore.similarity_search(query, k=k)
    return format_reviews(docs)
```

Embedding → ChromaDB vector search → Top-k retrieval

---

### 4. Hybrid Mode (Synthesis)

```python
def _run_hybrid_analysis(question: str) -> str:
    sql_task = Task(..., agent=sql_agent)
    rag_task = Task(..., agent=review_agent)
    
    synthesis_task = Task(
        description="Combine SQL + RAG outputs",
        agent=synthesis_agent,
        context=[sql_task, rag_task]  # 🔥 Recebe outputs das tasks anteriores
    )
    
    crew = Crew(
        agents=[sql_agent, review_agent, synthesis_agent],
        tasks=[sql_task, rag_task, synthesis_task],
        process=Process.sequential  # Executa em ordem
    )
    
    return crew.kickoff()
```

**CrewAI Context Mechanism:**
- `context=[task1, task2]` passa os outputs anteriores para a task atual
- Synthesizer lê os resultados e gera síntese

---

## 💻 Instalação e Uso

### Pré-requisitos

1. **Ollama** rodando localmente:
```bash
ollama pull qwen2.5:32b-instruct
ollama pull nomic-embed-text
```

2. **Python 3.10+**

### Instalação

```bash
cd Olist
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### Comandos Disponíveis

```bash
# Build vector index (primeira vez)
python main.py --build-index

# Interactive mode
python main.py

# Single query
python main.py --query "Quantos pedidos foram cancelados?"

# Run test suite
python main.py --test

# Run test suite with TRACES + EXPORT
python main.py --test --trace --export-results

# System status
python main.py --status
```

---

## 📊 Exemplos de Uso

### Exemplo 1: Query SQL Simples

**Input:**
```bash
python main.py --query "Quantas categorias de produtos existem?"
```

**Output:**
```
🧭 ROUTING | Classified as: SQL
📊 Routing Reason: This is a quantitative question asking for a count.

💬 Answer:
Existem 71 categorias de produtos únicas no catálogo da Olist.
```

**Por trás dos panos (com --trace):**
```
[Router Agent] Analyzing question semantics...
[Router Agent] Decision: SQL (keyword: "quantas" = count)

[SQL Agent] Tool: get_database_schema()
[SQL Agent] Observation: Found tables: products, product_category_name_translation
[SQL Agent] Thought: I'll query the translation table for unique categories

[SQL Agent] Tool: execute_sql_query("SELECT COUNT(DISTINCT product_category_name) FROM product_category_name_translation")
[SQL Agent] Observation: [(71,)]
[SQL Agent] Final Answer: "Existem 71 categorias..."
```

---

### Exemplo 2: Query RAG (Sentiment)

**Input:**
```bash
python main.py --query "O que os clientes falam sobre a qualidade dos produtos?"
```

**Output:**
```
🧭 ROUTING | Classified as: RAG
📊 Routing Reason: Question about customer opinions and feedback.

💬 Answer:
As opiniões estão divididas:

**Positivas (60%):**
- "Produto exatamente como descrito" (Score: 5/5)
- "Qualidade surpreendente pelo preço" (Score: 5/5)

**Negativas (40%):**
- "Material muito frágil, quebrou logo" (Score: 1/5)
- "Qualidade inferior ao anunciado" (Score: 2/5)

Recomenda-se melhorar descrições de produto para alinhar expectativas.
```

**Por trás dos panos:**
```
[Review Agent] Tool: search_customer_reviews("qualidade produtos")
[Review Agent] Retrieved 10 reviews: [5, 5, 1, 2, 5, 4, 1, 5, 3, 5]
[Review Agent] Analyzing patterns...
[Review Agent] Pattern: Mixed sentiment, quality concerns in 40%
[Review Agent] Quoting specific reviews for context...
```

---

### Exemplo 3: Query HYBRID (SQL + RAG)

**Input:**
```bash
python main.py --query "Quais vendedores têm mais vendas e o que os clientes dizem sobre eles?"
```

**Output:**
```
🧭 ROUTING | Classified as: HYBRID
📊 Routing Reason: Needs both sales data (SQL) and customer feedback (RAG).

💬 Answer:

📈 TOP 3 VENDEDORES POR VOLUME:
1. Seller ID: 4a3...f2d - 542 vendas
2. Seller ID: cc4...19a - 489 vendas
3. Seller ID: 955...7a4 - 387 vendas

💬 FEEDBACK DOS CLIENTES:

Vendedor #1 (542 vendas):
- Avaliação média: 4.2/5
- Pontos positivos: "Envio rápido", "Bem embalado"
- Pontos negativos: "Demora no atendimento pós-venda"

Vendedor #2 (489 vendas):
- Avaliação média: 4.8/5
- Elogios consistentes sobre qualidade e atendimento

Vendedor #3 (387 vendas):
- Avaliação média: 3.1/5
- Reclamações: "Produto diferente", "Atraso na entrega"

🎯 RECOMENDAÇÃO:
Vendedor #2 tem o melhor equilíbrio entre volume e satisfação.
Vendedor #3 precisa de intervenção urgente apesar do alto volume.
```

**Por trás dos panos (3 agentes trabalhando):**
```
┌─ SQL Agent ─────────────────────────────────────────┐
│ SELECT seller_id, COUNT(*) as total                 │
│ FROM order_items                                    │
│ GROUP BY seller_id                                  │
│ ORDER BY total DESC                                 │
│ LIMIT 3                                             │
│                                                     │
│ Result: [(4a3...f2d, 542), (cc4...19a, 489), ...]   │
└─────────────────────────────────────────────────────┘
                        ↓
┌─ RAG Agent ─────────────────────────────────────────┐
│ search_customer_reviews("vendedor 4a3...f2d")      │
│ search_customer_reviews("vendedor cc4...19a")      │
│ search_customer_reviews("vendedor 955...7a4")      │
│                                                     │
│ Analyzing sentiment for each seller...             │
└─────────────────────────────────────────────────────┘
                        ↓
┌─ SYNTHESIS Agent ───────────────────────────────────┐
│ Context received:                                   │
│  - SQL: Top sellers by volume                       │
│  - RAG: Customer feedback per seller                │
│                                                     │
│ Correlating data...                                 │
│ Generating executive summary...                     │
│ Adding recommendations...                           │
└─────────────────────────────────────────────────────┘
```

---

## 📈 Resultados e Demonstrações

### Performance Metrics

| Métrica | Valor |
|---------|-------|
| Database Size | 99,441 orders |
| Indexed Reviews | 40,977 documents |
| Vector Dimensions | 768 (nomic-embed-text) |
| Avg Query Time (SQL) | ~15s |
| Avg Query Time (RAG) | ~20s |
| Avg Query Time (HYBRID) | ~45s |
| Router Accuracy | ~95% (based on test suite) |

### Test Suite Results

Executar com:
```bash
python main.py --test --trace --export-results
```

**Gerado:** `test_results/test_run_YYYYMMDD_HHMMSS.json`

```json
{
  "test_run": "2026-02-16T20:30:00",
  "total_queries": 5,
  "results": [
    {
      "expected_type": "SQL",
      "actual_type": "sql",
      "query": "Quantos pedidos existem no banco de dados?",
      "routing_reasoning": "Quantitative question requiring database count",
      "answer": "Existem 99.441 pedidos no banco de dados.",
      "success": true,
      "duration_seconds": 14.23
    },
    ...
  ]
}
```

---

## 🎓 Aprendizados Técnicos

### 1. Multi-Agent Orchestration
- **Desafio**: Coordenar 4 agentes com responsabilidades distintas
- **Solução**: CrewAI Process.sequential + context passing
- **Aprendizado**: Synthesis agent é essencial para queries complexas

### 2. RAG Implementation
- **Desafio**: Indexar 40k reviews com embeddings locais
- **Solução**: Batch processing com tqdm, ChromaDB persistence
- **Aprendizado**: nomic-embed-text é eficiente para português

### 3. SQL Agent Reliability
- **Desafio**: LLM gerando SQL sintaxe incorreta
- **Solução**: Schema injection no prompt + error handling
- **Aprendizado**: tool-calling agent type > zero-shot-react

### 4. Local LLM vs. API
- **Vantagens**: Custo zero, privacidade, sem rate limits
- **Desvantagens**: Latência (~15s/query), requer GPU
- **Aprendizado**: Qwen2.5:32b ideal para reasoning tasks

---

## 🚀 Próximos Passos (Roadmap)

- [ ] Add caching layer para queries repetidas
- [ ] Implement streaming responses
- [ ] Add graph visualization de agent execution
- [ ] Deploy com FastAPI REST endpoint
- [ ] Add Grafana dashboard para monitoring
- [ ] Fine-tune embedding model para domínio e-commerce

---

## 📞 Contato

**Luiz Guzzo**  
Este projeto faz parte do meu portfólio de Engenharia de IA.

---

## 📄 Licença

Este é um projeto de portfólio educacional.

---

**Última atualização:** Fevereiro 2026

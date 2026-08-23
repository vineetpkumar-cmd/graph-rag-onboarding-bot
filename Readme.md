# Graph RAG Onboarding Assistant

A RAG-based chatbot for new employees, built with LangChain and Neo4j.
Answers questions grounded strictly in company documents — with an honest
refusal when the answer isn't in the docs.

## Architecture

- **LangChain** — document loading, chunking, embeddings, graph extraction
- **Neo4j** — vector index + knowledge graph in one database
- **Ollama** — local embeddings (qwen3-embedding) and chat (llama3.2)
- **gpt-4o-mini** — one-off graph extraction (optional, local models work too)

## Setup

1. Clone the repo
2. Create a virtual environment:
   python3 -m venv venv
   source venv/bin/activate
3. Install dependencies:
   pip install -r requirements.txt
4. Copy .env.example to .env and fill in your values:
   cp .env.example .env
5. Start Neo4j Desktop and ensure your instance is running

## Usage

Build the vector store (first time only):
  python build_vectorstore.py

Extract the knowledge graph (first time only):
  python build_graph.py

Run the chatbot:
  python chatbot_graph.py

## Files

| File | Purpose |
|------|---------|
| build_vectorstore.py | Embed docs into Neo4j vector index |
| build_graph.py | Extract knowledge graph via LLM |
| chatbot.py | Plain RAG chatbot (Step 5) |
| chatbot_graph.py | Graph-aware RAG chatbot (Step 7) |
| load_docs.py | Test document loading |
| test_connection.py | Test Neo4j connection |
| docs/ | Sample onboarding documents |
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_neo4j import Neo4jVector

load_dotenv()

# 1. Load and split (same as Step 3)
txt_loader = DirectoryLoader("docs", glob="**/*.txt", loader_cls=TextLoader)
pdf_loader = DirectoryLoader("docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
documents = txt_loader.load() + pdf_loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print(f"{len(chunks)} chunks ready")

# 2. Embed them and store in Neo4j
vector_store = Neo4jVector.from_documents(
    chunks,
    embedding=OllamaEmbeddings(model="qwen3-embedding:0.6b"),
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    index_name="onboarding_chunks_local",
)
print("Stored in Neo4j with embeddings!")

# 3. Test: semantic search
results = vector_store.similarity_search("How do I get VPN access?", k=2)
print("\n--- Top match ---")
print(results[0].page_content[:300])
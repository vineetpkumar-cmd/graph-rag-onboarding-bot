import os
import warnings
warnings.filterwarnings("ignore")
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

load_dotenv()

# 1. Load and chunk (same as before)
txt_loader = DirectoryLoader("docs", glob="**/*.txt", loader_cls=TextLoader)
pdf_loader = DirectoryLoader("docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
documents = txt_loader.load() + pdf_loader.load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(documents)

# 2. Connect to Neo4j
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

# 3. The extractor: LLM + constraints on what to look for
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=["Team", "System", "Process", "Policy", "Training", "Role"],
    allowed_relationships=["OWNS", "REQUIRES", "APPROVES", "CONTACT_FOR", "PART_OF"],
)

# 4. Extract (this is the slow part — one LLM call per chunk)
print("Extracting graph from chunks... this takes a few minutes locally")
graph_docs = []
for i, chunk in enumerate(chunks, 1):
    print(f"Processing chunk {i}/{len(chunks)}...")
    graph_docs += transformer.convert_to_graph_documents([chunk])

# 5. Write to Neo4j, linked back to source chunks
graph.add_graph_documents(graph_docs, include_source=True)
print("Graph built!")

# 6. Peek at what we got
result = graph.query("""
    MATCH (a)-[r]->(b)
    WHERE NOT type(r) IN ['MENTIONS']
    RETURN labels(a)[0] AS from_type, a.id AS from_node,
           type(r) AS rel, b.id AS to_node LIMIT 20
""")
for row in result:
    print(f"  ({row['from_node']}) -[{row['rel']}]-> ({row['to_node']})")
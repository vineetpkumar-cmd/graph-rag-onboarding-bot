import os
from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph

# Read the .env file into environment variables
load_dotenv()

# Connect to Neo4j using those variables
graph = Neo4jGraph(
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
)

# Run a tiny test query
result = graph.query("RETURN 'Connection successful!' AS message")
print(result[0]["message"])

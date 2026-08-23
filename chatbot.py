import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_neo4j import Neo4jVector
from langchain_core.prompts import ChatPromptTemplate
import warnings
warnings.filterwarnings("ignore")

load_dotenv()

# 1. Reconnect to the vector store we built in Step 4
vector_store = Neo4jVector.from_existing_index(
    embedding=OllamaEmbeddings(model="qwen3-embedding:0.6b"),
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    index_name="onboarding_chunks"
)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# 2. The chat model (local)
llm = ChatOllama(model="llama3.2", temperature=0)

# 3. The prompt: how we instruct the model to behave
prompt = ChatPromptTemplate.from_template("""
You are an onboarding assistant for new employees.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know — please contact the People Team."

Context:
{context}

Question: {question}

Answer:""")

# 4. Ask questions in a loop
print("Onboarding bot ready. Type a question (or 'quit'):\n")
while True:
    question = input("You: ")
    if question.lower() in ("quit", "exit"):
        break
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    chain = prompt | llm
    answer = chain.invoke({"context": context, "question": question})
    print(f"\nBot: {answer.content}\n")
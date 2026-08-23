from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load every .txt and pdf file in the docs folder
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

txt_loader = DirectoryLoader("docs", glob="**/*.txt", loader_cls=TextLoader)
pdf_loader = DirectoryLoader("docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
documents = txt_loader.load() + pdf_loader.load()
print(f"Loaded {len(documents)} document(s)")

# 2. Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # ~1000 characters per chunk
    chunk_overlap=200,    # chunks share 200 chars so ideas aren't cut mid-thought
)
chunks = splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

# 3. Peek at the first chunk
print("\n--- First chunk ---")
print(chunks[0].page_content)
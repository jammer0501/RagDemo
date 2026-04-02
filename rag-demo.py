import os
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings

# Load API key
dotenv_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=dotenv_path)

# Configure LLM and embedding model
Settings.llm = Anthropic(
    model="claude-haiku-4-5-20251001",
    api_key=os.getenv("ANTHROPIC_API_KEY")
)
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Set up Chroma
chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_or_create_collection("campaign_docs")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Check if index already exists
collection_count = chroma_collection.count()

if collection_count == 0:
    print("No existing index found - building index...")
    documents = SimpleDirectoryReader("documents").load_data()
    print(f"Loaded {len(documents)} document chunks")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context
    )
    print("Index built successfully!")
else:
    print(f"Existing index found with {collection_count} chunks - skipping indexing...")
    index = VectorStoreIndex.from_vector_store(vector_store)

# Create query engine
query_engine = index.as_query_engine(similarity_top_k=5)

# Query loop
print("\nRAG pipeline ready! Type your questions below (type 'quit' to exit)\n")
while True:
    question = input("Your question: ")
    if question.lower() == "quit":
        break
    response = query_engine.query(question)
    print(f"\nAnswer: {response}\n")
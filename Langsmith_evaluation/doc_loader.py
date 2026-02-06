from bs4 import BeautifulSoup as Soup
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import RecursiveUrlLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Configure Ollama embeddings with nomic-embed-text
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434"  # Default Ollama URL
)

# Check if chroma database already exists
persist_directory = "./chroma_langchain_db"
if os.path.exists(persist_directory) and os.listdir(persist_directory):
    print("📂 Found existing chroma database, loading...")
    
    # Load existing vector store
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    
    print("✅ Successfully loaded existing vector store!")
    
else:
    print("🔄 Creating new chroma database...")
    
    # Define the URL to load documents from
    url = "https://python.langchain.com/v0.3/docs/langchain_expression_language/"
    
    # Load documents using a recursive URL loader
    loader = RecursiveUrlLoader(
        url=url, max_depth=20, extractor=lambda x: Soup(x, "html.parser").text
    )
    docs = loader.load()
    
    print(f"📄 Loaded {len(docs)} documents")
    
    # Split documents into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    print(f"✂️ Split into {len(splits)} chunks")
    
    # Create a vector store from the document splits
    vectorstore = Chroma.from_documents(
        documents=splits, 
        embedding=embeddings,
        persist_directory=persist_directory  # Persist the database
    )
    
    print("✅ Vector store created and persisted successfully!")

# Set up the retriever from the vector store
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}  # Return top 4 most relevant documents
)

print("🔍 Retriever configured successfully!")

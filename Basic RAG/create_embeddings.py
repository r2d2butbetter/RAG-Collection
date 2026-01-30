import getpass
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
# from langchain_community.vectorstores import Chroma #deprecated
from langchain_chroma import Chroma

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")


loader = PyPDFLoader('./nke-10k-2023.pdf')
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, add_start_index=True)

split_data = text_splitter.split_documents(docs)

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_1 = embeddings.embed_query(split_data[0].page_content)
embedding_dim = len(vector_1)
print(f"Generating vectors of length: {len(vector_1)}\n")

vector_store = Chroma("vector-db", embedding_function=embeddings, persist_directory='./chroma_db')
ids = vector_store.add_documents(docs)

print(f"Added {len(ids)} vectors to the vectorstore")
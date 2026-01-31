from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


loader = PyPDFLoader("./nke-10k-2023.pdf")
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
split_docs = text_splitter.split_documents(docs)


embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = Chroma(collection_name="vector-db", embedding_function=embeddings, persist_directory="./chroma_db")


ids = vector_store.add_documents(split_docs)

print(f"Added {len(ids)} documents to the db")
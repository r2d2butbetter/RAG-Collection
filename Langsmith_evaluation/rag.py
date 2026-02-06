from langchain_ollama import ChatOllama
from langsmith import traceable
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
import sys
import os

# Add the current directory to the Python path to import doc_loader
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from doc_loader import retriever

class RagBot:
    def __init__(self, retriever, model: str = "llama3.2"):
        self._retriever = retriever
        # Initialize ChatOllama
        self._llm = ChatOllama(
            model=model,
            temperature=0,
            base_url="http://localhost:11434"  # Default Ollama URL
        )
        
        # Create the RAG prompt template
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are a helpful AI assistant with expertise in LangChain Expression Language (LCEL).\n"
             "Use the following retrieved documents to provide accurate and concise answers.\n\n"
             "Retrieved Documents:\n{context}\n\n"
             "Instructions:\n"
             "- Base your answer primarily on the provided documents\n"
             "- If the documents don't contain enough information, say so\n"
             "- Be concise but thorough\n"
             "- Include code examples when relevant"),
            ("human", "{question}")
        ])
        
        # Create the RAG chain
        self._rag_chain = (
            {"context": self._retriever | self._format_docs, "question": RunnablePassthrough()}
            | self._prompt
            | self._llm
            | StrOutputParser()
        )

    def _format_docs(self, docs):
        """Format retrieved documents for the prompt"""
        return "\n\n".join(doc.page_content for doc in docs)

    @traceable(name="retrieve_docs")
    def retrieve_docs(self, question):
        """Retrieve relevant documents for the given question"""
        return self._retriever.invoke(question)

    @traceable(name="invoke_llm")
    def invoke_llm(self, question, docs):
        """Use the retrieved documents to generate a response"""
        context = self._format_docs(docs)
        
        # Get response from the model
        response = self._rag_chain.invoke(question)
        
        return {
            "answer": response,
            "contexts": [doc.page_content for doc in docs],
        }

    @traceable(name="get_answer")
    def get_answer(self, question: str):
        """Get the answer by retrieving documents and invoking the LLM"""
        docs = self.retrieve_docs(question)
        return self.invoke_llm(question, docs)

# Instantiate the RAG bot
rag_bot = RagBot(retriever)

if __name__ == "__main__":
    # Test the RAG bot
    response = rag_bot.get_answer("What is LCEL and how do you use it?")
    print("Question: What is LCEL and how do you use it?")
    print(f"Answer: {response['answer'][:200]}...")
    print(f"Retrieved {len(response['contexts'])} documents")

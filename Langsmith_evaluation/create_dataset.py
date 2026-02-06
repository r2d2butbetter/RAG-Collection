from langsmith import Client
import uuid
import os

# Initialize Langsmith client
client = Client()

# Define comprehensive QA pairs about LangChain Expression Language
inputs = [
    # Basic LCEL concepts
    "What is LCEL and what are its main benefits?",
    "How can I directly pass a string to a runnable and use it to construct the input needed for my prompt?",
    "How can I make the output of my LCEL chain a string?",
    "How can I apply a custom function to one of the inputs of an LCEL chain?",
    
    # Advanced LCEL usage
    "How do I create parallel execution in LCEL chains?",
    "What is RunnablePassthrough and when should I use it?",
    "How can I handle branching logic in LCEL chains?",
    "How do I add retry logic to an LCEL chain?",
    
    # Integration and composition
    "How can I combine multiple chains using LCEL?",
    "How do I use LCEL with vector databases for RAG applications?",
    "What is the difference between RunnableLambda and regular functions in chains?",
    "How can I add streaming support to my LCEL chain?"
]

outputs = [
    # Basic LCEL concepts
    "LCEL (LangChain Expression Language) is a declarative way to compose chains in LangChain. Benefits include: easy composition with the pipe operator |, streaming support, parallel execution, optimized performance, and easier debugging. It provides a more intuitive syntax compared to legacy chain approaches.",
    
    "Use RunnablePassthrough. Example: from langchain_core.runnables import RunnablePassthrough; from langchain_core.prompts import ChatPromptTemplate; prompt = ChatPromptTemplate.from_template('Tell a joke about: {input}'); runnable = {'input': RunnablePassthrough()} | prompt | model; runnable.invoke('flowers')",
    
    "Use StrOutputParser. Example: from langchain_core.output_parsers import StrOutputParser; from langchain_core.prompts import ChatPromptTemplate; prompt = ChatPromptTemplate.from_template('Tell me a joke about {topic}'); chain = prompt | model | StrOutputParser(); result = chain.invoke({'topic': 'programming'})",
    
    "Use RunnableLambda with itemgetter. Example: from operator import itemgetter; from langchain_core.runnables import RunnableLambda; def length_function(text): return len(text); chain = {'prompt_input': itemgetter('foo') | RunnableLambda(length_function)} | prompt | model; chain.invoke({'foo':'hello world'})",
    
    # Advanced LCEL usage
    "Use RunnableParallel or dictionary syntax for parallel execution. Example: from langchain_core.runnables import RunnableParallel; parallel_chain = RunnableParallel(joke=joke_chain, poem=poem_chain); # or use dict syntax: parallel_chain = {'joke': joke_chain, 'poem': poem_chain}",
    
    "RunnablePassthrough passes input unchanged through the chain. Use it when you need to preserve the original input alongside transformations. Example: chain = {'question': RunnablePassthrough(), 'context': retriever} | prompt | model",
    
    "Use RunnableBranch for conditional logic. Example: from langchain_core.runnables import RunnableBranch; branch = RunnableBranch((lambda x: 'math' in x, math_chain), (lambda x: 'history' in x, history_chain), default_chain)",
    
    "Use .with_retry() method or RunnableRetry. Example: chain_with_retry = chain.with_retry(stop_after_attempt=3, wait_exponential_jitter=True); # or use RunnableRetry wrapper",
    
    # Integration and composition  
    "Chain multiple components using the pipe operator |. Example: full_chain = retriever | format_docs | prompt | model | output_parser; You can also use RunnableSequence explicitly for more control.",
    
    "Create a RAG chain by piping retriever to context formatting, then to prompt and model. Example: rag_chain = {'context': retriever | format_docs, 'question': RunnablePassthrough()} | prompt | model | StrOutputParser()",
    
    "RunnableLambda wraps functions to make them composable in chains and provides additional features like async support, retry logic, and better error handling. Regular functions need to be wrapped to participate in LCEL chains.",
    
    "LCEL chains support streaming by default. Use .stream() method: for chunk in chain.stream(input): print(chunk, end='', flush=True). You can also use .astream() for async streaming."
]

# Create QA pairs
qa_pairs = [{"question": q, "answer": a} for q, a in zip(inputs, outputs)]

# Dataset parameters
dataset_name = "RAG_test_LCEL"
dataset_description = "Comprehensive QA pairs about LangChain Expression Language (LCEL) for RAG evaluation"

def create_or_update_dataset():
    """Create a new dataset or update existing one with comprehensive LCEL questions"""
    try:
        # Check if dataset already exists
        try:
            existing_datasets = [ds for ds in client.list_datasets() if ds.name == dataset_name]
            if existing_datasets:
                print(f"Dataset '{dataset_name}' already exists. Adding new examples...")
                dataset = existing_datasets[0]
            else:
                # Create new dataset
                print(f"Creating new dataset: {dataset_name}")
                dataset = client.create_dataset(
                    dataset_name=dataset_name,
                    description=dataset_description,
                )
        except Exception as e:
            print(f"Error checking/creating dataset: {e}")
            return None
        
        # Add examples to the dataset
        print(f"Adding {len(qa_pairs)} examples to the dataset...")
        created_examples = client.create_examples(
            inputs=[{"question": pair["question"]} for pair in qa_pairs],
            outputs=[{"answer": pair["answer"]} for pair in qa_pairs],
            dataset_id=dataset.id,
        )
        
        print(f"Successfully created dataset '{dataset_name}' with {len(created_examples)} examples")
        print(f"Dataset ID: {dataset.id}")
        return dataset
        
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return None

def list_dataset_examples(dataset_name: str = "RAG_test_LCEL"):
    """List examples in the dataset"""
    try:
        datasets = [ds for ds in client.list_datasets() if ds.name == dataset_name]
        if not datasets:
            print(f"Dataset '{dataset_name}' not found")
            return
        
        dataset = datasets[0]
        examples = list(client.list_examples(dataset_id=dataset.id))
        
        print(f"\nDataset '{dataset_name}' contains {len(examples)} examples:")
        for i, example in enumerate(examples[:5], 1):  # Show first 5 examples
            question = example.inputs.get("question", "")
            answer = example.outputs.get("answer", "")
            print(f"\n{i}. Question: {question[:100]}...")
            print(f"   Answer: {answer[:100]}...")
        
        if len(examples) > 5:
            print(f"\n... and {len(examples) - 5} more examples")
            
    except Exception as e:
        print(f"Error listing dataset examples: {e}")

if __name__ == "__main__":
    # Set up Langsmith environment variables if needed
    print("Make sure you have set the following environment variables:")
    print("- LANGCHAIN_TRACING=true")
    print("- LANGCHAIN_ENDPOINT=https://api.smith.langchain.com")
    print("- LANGCHAIN_API_KEY=your_api_key_here")
    print("- LANGCHAIN_PROJECT=rag-evaluation-ollama")
    print()
    
    # Create or update the dataset
    dataset = create_or_update_dataset()
    
    if dataset:
        print("\n" + "="*60)
        print("Dataset creation completed successfully!")
        print("="*60)
        
        # List examples in the dataset
        list_dataset_examples(dataset_name)
        
        print("\nYou can now run evaluations using this dataset in rag_chain_functions.py")
    else:
        print("Failed to create dataset. Please check your Langsmith configuration.")

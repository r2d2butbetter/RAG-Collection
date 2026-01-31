from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy, 
    context_precision,
    context_recall
)
from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.messages import ToolMessage

from agent import agent

questions = [
    "What trademarks and patents does NIKE have?", 
    "What is Nike's strategy regarding consumer data?",
    "Does Nike use renewable energy?"
]

ground_truths = [
    "Nike owns trademarks like 'Just Do It' and the Swoosh, and holds various patents for footwear cushioning and manufacturing technologies.",
    "Nike uses consumer data to personalize products and services, improve customer retention, and inform marketing strategies.",
    "Yes, Nike is committed to using renewable energy in its owned and operated facilities."
]

def run_evaluation():
    answers = []
    contexts = []

    print("Running Agent Evaluation")

    for query in questions:
        print(f"Processing: {query}")
        
        inputs = {"messages": [{"role": "user", "content": query}]}
        response = agent.invoke(inputs)
        
        final_message = response["messages"][-1]
        answers.append(final_message.content)
        
        retrieved_docs_for_query = []
        
        for msg in response["messages"]:
            if isinstance(msg, ToolMessage) and msg.artifact:
                for doc in msg.artifact:
                    retrieved_docs_for_query.append(doc.page_content)
            
        contexts.append(retrieved_docs_for_query)

    print("\nPreparing evaluation data for ragas")
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }

    dataset = Dataset.from_dict(data)

    llm = ChatOllama(model="llama3.2", temperature=0)
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    print("\nGrading the Agent")
    
    results = evaluate(
        dataset=dataset, 
        metrics=metrics,
        llm=llm, 
        embeddings=embeddings
    )
    
    print("\n--- Evaluation Results ---")
    print(results)
    return results
    
if __name__ == "__main__":
    run_evaluation()
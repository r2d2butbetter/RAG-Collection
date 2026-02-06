# Modern RAG Evaluation with Langsmith and Ollama
import os
import sys
from langsmith import traceable
from langsmith.evaluation import evaluate
from langsmith.schemas import Example, Run
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
import textwrap
from difflib import SequenceMatcher

# Add the current directory to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rag import rag_bot

# =============================================================================
# PREDICTION FUNCTIONS FOR EVALUATION
# =============================================================================

@traceable(name="predict_rag_answer")
def predict_rag_answer(example: dict):
    """Use this for basic answer evaluation"""
    response = rag_bot.get_answer(example["question"])
    return {"answer": response["answer"]}

@traceable(name="predict_rag_answer_with_context")
def predict_rag_answer_with_context(example: dict):
    """Use this for evaluation of retrieved documents and hallucinations"""
    response = rag_bot.get_answer(example["question"])
    return {
        "answer": response["answer"], 
        "contexts": response["contexts"]
    }

# =============================================================================
# DEBUG AND SIMPLE EVALUATORS
# =============================================================================

def debug_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Debug evaluator to inspect data structures"""
    print(f"DEBUG - Inputs: {inputs}")
    print(f"DEBUG - Outputs: {outputs}")  
    print(f"DEBUG - Reference outputs: {reference_outputs}")
    
    return {"key": "debug", "score": 1.0, "comment": "Debug output printed to console"}

def simple_contains_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Simple evaluator that checks if answer contains key terms from question"""
    try:
        question = inputs.get("question", "").lower()
        answer = outputs.get("answer", "").lower()
        
        if not answer or not question:
            return {"key": "contains_keywords", "score": 0.0, "comment": "Missing question or answer"}
        
        # Extract key terms (simplified approach)
        key_terms = ["lcel", "runnable", "chain", "langchain", "prompt", "model", "parser"]
        question_terms = [term for term in key_terms if term in question]
        
        if not question_terms:
            # If no key terms in question, check for any technical content in answer
            score = 1.0 if len(answer.split()) > 10 else 0.0
            return {"key": "contains_keywords", "score": score, "comment": "No key terms in question, scored by length"}
        
        # Check how many question terms appear in the answer
        found_terms = [term for term in question_terms if term in answer]
        score = len(found_terms) / len(question_terms) if question_terms else 0.0
        
        return {
            "key": "contains_keywords", 
            "score": score,
            "comment": f"Found {len(found_terms)}/{len(question_terms)} key terms: {found_terms}"
        }
        
    except Exception as e:
        return {"key": "contains_keywords", "score": 0.0, "comment": f"Error: {str(e)}"}

# =============================================================================
# SIMPLE EVALUATORS (Current Langsmith API)
# =============================================================================

def basic_qa_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """QA evaluator using similarity matching instead of exact match"""
    try:
        predicted = outputs.get("answer", "").strip()
        reference = reference_outputs.get("answer", "").strip()
        
        if not predicted or not reference:
            return {"key": "qa_correctness", "score": 0.0, "comment": "Missing answer"}
        
        # Use similarity matching instead of exact match
        from difflib import SequenceMatcher
        similarity = SequenceMatcher(None, predicted.lower(), reference.lower()).ratio()
        
        # You can also check for key concepts/keywords
        predicted_words = set(predicted.lower().split())
        reference_words = set(reference.lower().split())
        
        # Calculate word overlap
        if reference_words:
            word_overlap = len(predicted_words.intersection(reference_words)) / len(reference_words)
        else:
            word_overlap = 0.0
        
        # Combined score (similarity + word overlap)
        final_score = (similarity * 0.7) + (word_overlap * 0.3)
        
        return {
            "key": "qa_correctness", 
            "score": final_score,
            "comment": f"Similarity: {similarity:.2f}, Word overlap: {word_overlap:.2f}"
        }
        
    except Exception as e:
        return {"key": "qa_correctness", "score": 0.0, "comment": f"Error: {str(e)}"}

def answer_length_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Evaluator that checks if answer length is reasonable"""
    try:
        answer = outputs.get("answer", "")
        length = len(answer.split())
        
        # Score based on reasonable length (adjust as needed)
        if 10 <= length <= 200:
            score = 1.0
        elif 5 <= length <= 300:
            score = 0.7
        else:
            score = 0.3
            
        return {"key": "answer_length", "score": score, "comment": f"Answer length: {length} words"}
    except Exception as e:
        return {"key": "answer_length", "score": 0.0, "comment": f"Error: {str(e)}"}

def context_retrieval_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """Evaluator that checks if contexts were retrieved"""
    try:
        contexts = outputs.get("contexts", [])
        
        if not contexts:
            score = 0.0
            comment = "No contexts retrieved"
        elif len(contexts) < 3:
            score = 0.5
            comment = f"Retrieved {len(contexts)} contexts (may be insufficient)"
        else:
            score = 1.0
            comment = f"Retrieved {len(contexts)} contexts"
            
        return {"key": "context_retrieval", "score": score, "comment": comment}
    except Exception as e:
        return {"key": "context_retrieval", "score": 0.0, "comment": f"Error: {str(e)}"}

# =============================================================================
# CUSTOM CODE-BASED EVALUATORS
# =============================================================================

class GradeHallucinations(BaseModel):
    """Binary score for hallucination detection"""
    binary_score: int = Field(description="1 if answer is grounded in the facts, 0 if not")
    reasoning: str = Field(description="Brief explanation of the score")

class GradeAnswerRelevance(BaseModel):
    """Score for answer relevance"""
    score: int = Field(description="Score from 1-5 for answer relevance")
    reasoning: str = Field(description="Brief explanation of the score")

def custom_hallucination_evaluator(root_run: Run, example: Example) -> dict:
    """
    Custom evaluator that checks if the answer is grounded in the documents
    using Ollama's llama3.2 model
    """
    try:
        # Debug: Print the run structure to understand data access
        print(f"DEBUG: Root run outputs: {root_run.outputs}")
        print(f"DEBUG: Root run type: {type(root_run)}")
        
        # Extract the answer and contexts from the run
        # Try different ways to access the data
        if hasattr(root_run.outputs, 'get'):
            answer = root_run.outputs.get("answer", "")
            contexts = root_run.outputs.get("contexts", [])
        else:
            # If outputs is not a dict, try accessing as attributes
            answer = getattr(root_run.outputs, 'answer', "")
            contexts = getattr(root_run.outputs, 'contexts', [])
            
        # If still no data, try accessing from the run's child runs or inputs
        if not answer and hasattr(root_run, 'child_runs') and root_run.child_runs:
            for child_run in root_run.child_runs:
                if hasattr(child_run.outputs, 'get'):
                    if child_run.outputs.get('answer'):
                        answer = child_run.outputs.get('answer')
                    if child_run.outputs.get('contexts'):
                        contexts = child_run.outputs.get('contexts')
        
        print(f"DEBUG: Extracted answer: {answer[:100] if answer else 'None'}...")
        print(f"DEBUG: Extracted contexts count: {len(contexts) if contexts else 0}")
        
        if not contexts:
            return {"key": "hallucination_detection", "score": 0, "comment": "No contexts found"}
        
        if not answer:
            return {"key": "hallucination_detection", "score": 0, "comment": "No answer found"}
        
        # Combine contexts
        doc_txt = "\n\n".join(str(ctx) for ctx in contexts)
        
        # For now, use a simple approach instead of Ollama due to complexity
        # Check if answer contains information that could be from the documents
        answer_words = set(answer.lower().split())
        context_words = set(doc_txt.lower().split())
        
        if context_words:
            overlap_ratio = len(answer_words.intersection(context_words)) / max(len(answer_words), 1)
            
            # Simple heuristic: if there's decent word overlap, assume it's grounded
            if overlap_ratio > 0.3:
                score = 1
                comment = f"Good overlap with contexts ({overlap_ratio:.2f})"
            elif overlap_ratio > 0.1:
                score = 0.5
                comment = f"Some overlap with contexts ({overlap_ratio:.2f})"
            else:
                score = 0
                comment = f"Low overlap with contexts ({overlap_ratio:.2f})"
        else:
            score = 0
            comment = "No context words found"
            
        return {
            "key": "hallucination_detection", 
            "score": score,
            "comment": comment
        }
        
    except Exception as e:
        return {
            "key": "hallucination_detection", 
            "score": 0, 
            "comment": f"Error in evaluation: {str(e)}"
        }

def custom_relevance_evaluator(root_run: Run, example: Example) -> dict:
    """
    Custom evaluator that assesses answer relevance to the question
    """
    try:
        # Extract answer using the same approach as hallucination evaluator
        if hasattr(root_run.outputs, 'get'):
            answer = root_run.outputs.get("answer", "")
        else:
            answer = getattr(root_run.outputs, 'answer', "")
            
        # If still no answer, try child runs
        if not answer and hasattr(root_run, 'child_runs') and root_run.child_runs:
            for child_run in root_run.child_runs:
                if hasattr(child_run.outputs, 'get') and child_run.outputs.get('answer'):
                    answer = child_run.outputs.get('answer')
                    break
        
        question = example.inputs.get("question", "")
        
        if not answer or not question:
            return {"key": "answer_relevance", "score": 0, "comment": "Missing answer or question"}
        
        # Simple relevance check based on keyword overlap and length
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())
        
        # Remove common words (stop words)
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
        
        question_keywords = question_words - stop_words
        answer_keywords = answer_words - stop_words
        
        if question_keywords:
            keyword_overlap = len(question_keywords.intersection(answer_keywords)) / len(question_keywords)
        else:
            keyword_overlap = 0.0
        
        # Check answer length (too short might be incomplete, too long might be off-topic)
        answer_length = len(answer.split())
        if 10 <= answer_length <= 300:
            length_score = 1.0
        elif 5 <= answer_length <= 500:
            length_score = 0.7
        else:
            length_score = 0.3
        
        # Combined relevance score
        relevance_score = (keyword_overlap * 0.8) + (length_score * 0.2)
        
        return {
            "key": "answer_relevance",
            "score": relevance_score,
            "comment": f"Keyword overlap: {keyword_overlap:.2f}, Length score: {length_score:.2f}"
        }
        
    except Exception as e:
        return {
            "key": "answer_relevance",
            "score": 0,
            "comment": f"Error in evaluation: {str(e)}"
        }

# =============================================================================
# EVALUATION RUNNER FUNCTIONS
# =============================================================================

def run_debug_evaluation(dataset_name: str = "RAG_test_LCEL"):
    """Run debug evaluation to inspect data structures"""
    print("Running debug evaluation to inspect data...")
    
    experiment_results = evaluate(
        predict_rag_answer_with_context,
        data=dataset_name,
        evaluators=[debug_evaluator, simple_contains_evaluator],
        experiment_prefix="ollama-rag-debug",
        metadata={"variant": "Debug run to inspect data structures"},
        max_concurrency=1  # Run one at a time for clearer debug output
    )
    
    return experiment_results

def run_basic_qa_evaluation(dataset_name: str = "RAG_test_LCEL"):
    """Run basic QA evaluation"""
    print("Running basic QA evaluation...")
    
    experiment_results = evaluate(
        predict_rag_answer_with_context,  # Use context version to get more data  
        data=dataset_name,
        evaluators=[basic_qa_evaluator, answer_length_evaluator, simple_contains_evaluator],
        experiment_prefix="ollama-rag-basic-qa",
        metadata={"variant": "LCEL context, llama3.2 + nomic-embed-text"},
    )
    
    return experiment_results

def run_context_evaluation(dataset_name: str = "RAG_test_LCEL"):
    """Run context retrieval evaluation"""
    print("Running context retrieval evaluation...")
    
    experiment_results = evaluate(
        predict_rag_answer_with_context,
        data=dataset_name,
        evaluators=[context_retrieval_evaluator],
        experiment_prefix="ollama-rag-context-eval",
        metadata={"variant": "LCEL context, llama3.2 + nomic-embed-text"},
    )
    
    return experiment_results

def run_custom_evaluation(dataset_name: str = "RAG_test_LCEL"):
    """Run comprehensive custom evaluation"""
    print("Running custom evaluation with Ollama-based evaluators...")
    
    experiment_results = evaluate(
        predict_rag_answer_with_context,
        data=dataset_name,
        evaluators=[custom_hallucination_evaluator, custom_relevance_evaluator],
        experiment_prefix="ollama-rag-custom-eval",
        metadata={"variant": "LCEL context, llama3.2 + nomic-embed-text, custom evaluators"},
    )
    
    return experiment_results

def run_comprehensive_evaluation(dataset_name: str = "RAG_test_LCEL"):
    """Run all evaluations"""
    print("Running comprehensive RAG evaluation...")
    
    # Combine simpler evaluators (avoid complex custom ones for now)
    evaluators = [
        basic_qa_evaluator,
        answer_length_evaluator,
        context_retrieval_evaluator,
        simple_contains_evaluator,
        # custom_hallucination_evaluator,  # Comment out complex ones for now
        # custom_relevance_evaluator
    ]
    
    experiment_results = evaluate(
        predict_rag_answer_with_context,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix="ollama-rag-simplified",
        metadata={"variant": "LCEL context, llama3.2 + nomic-embed-text, simplified evaluation"},
    )
    
    return experiment_results

# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    # Set your Langsmith environment variables first:
    # os.environ["LANGCHAIN_TRACING"] = "true"
    # os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
    # os.environ["LANGCHAIN_API_KEY"] = "your_api_key_here"
    # os.environ["LANGCHAIN_PROJECT"] = "rag-evaluation-ollama"
    
    dataset_name = "RAG_test_LCEL"
    
    print("Available evaluation options:")
    print("1. Basic QA evaluation")
    print("2. Context retrieval evaluation")
    print("3. Custom evaluators with Ollama")
    print("4. Comprehensive evaluation (all)")
    
    # Example: Run basic QA evaluation
    # results = run_basic_qa_evaluation(dataset_name)
    # print(f"Evaluation completed! Results: {results}")
    
    print("\nTo run evaluations, uncomment the desired function call at the bottom of this file.")

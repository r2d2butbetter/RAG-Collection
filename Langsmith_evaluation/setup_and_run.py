"""
RAG Evaluation with Langsmith and Ollama - Complete Setup and Tutorial

This script demonstrates how to set up and run comprehensive RAG evaluation
using Langsmith with Ollama models (llama3.2 + nomic-embed-text).

Prerequisites:
1. Ollama installed and running (localhost:11434)
2. Models pulled: ollama pull llama3.2 && ollama pull nomic-embed-text
3. Langsmith account and API key set up
4. All Python packages installed
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def setup_environment():
    """Configure Langsmith environment variables"""
    print("Setting up Langsmith environment...")
    
    # Check if environment variables are already set
    required_vars = ["LANGCHAIN_API_KEY", "LANGCHAIN_TRACING", "LANGCHAIN_PROJECT"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print("⚠️  Missing required environment variables:")
        print("Please set the following environment variables:")
        print("  export LANGCHAIN_TRACING=true")
        print("  export LANGCHAIN_ENDPOINT=https://api.smith.langchain.com")
        print("  export LANGCHAIN_API_KEY=your_api_key_here")
        print("  export LANGCHAIN_PROJECT=rag-evaluation-ollama")
        print()
        print("You can also create a .env file with these variables.")
        return False
    
    print("✅ Environment variables configured!")
    return True

def check_ollama_connection():
    """Check if Ollama is running and models are available"""
    import requests
    
    try:
        # Check if Ollama is running
        response = requests.get("http://localhost:11434/api/version", timeout=5)
        if response.status_code == 200:
            print("✅ Ollama is running")
            
            # Check if required models are available
            models_response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if models_response.status_code == 200:
                models = models_response.json()
                model_names = [model["name"] for model in models.get("models", [])]
                
                required_models = ["llama3.2", "nomic-embed-text"]
                missing_models = [model for model in required_models if not any(model in name for name in model_names)]
                
                if missing_models:
                    print(f"⚠️  Missing required models: {missing_models}")
                    print("Please run:")
                    for model in missing_models:
                        print(f"  ollama pull {model}")
                    return False
                else:
                    print("✅ Required models are available")
                    return True
            else:
                print("⚠️  Could not check available models")
                return False
        else:
            print("❌ Ollama is not running")
            return False
            
    except requests.exceptions.RequestException:
        print("❌ Could not connect to Ollama (ensure it's running on localhost:11434)")
        return False

def setup_documents():
    """Load and process documents for the RAG system"""
    print("\n📚 Setting up document store...")
    
    try:
        from doc_loader import retriever
        print("✅ Documents loaded and vector store created")
        return retriever
    except Exception as e:
        print(f"❌ Error setting up documents: {e}")
        return None

def setup_dataset():
    """Create or verify the evaluation dataset"""
    print("\n📊 Setting up evaluation dataset...")
    
    try:
        from create_dataset import create_or_update_dataset
        dataset = create_or_update_dataset()
        if dataset:
            print("✅ Evaluation dataset ready")
            return dataset
        else:
            print("❌ Failed to create dataset")
            return None
    except Exception as e:
        print(f"❌ Error setting up dataset: {e}")
        return None

def test_rag_system():
    """Test the RAG system with a sample question"""
    print("\n🧪 Testing RAG system...")
    
    try:
        from rag import rag_bot
        
        test_question = "What is LCEL and how does it work?"
        response = rag_bot.get_answer(test_question)
        
        print(f"Question: {test_question}")
        print(f"Answer: {response['answer'][:200]}...")
        print(f"Retrieved {len(response['contexts'])} relevant documents")
        print("✅ RAG system is working!")
        return True
        
    except Exception as e:
        print(f"❌ Error testing RAG system: {e}")
        return False

def run_evaluations():
    """Run comprehensive RAG evaluations"""
    print("\n🔍 Running evaluations...")
    
    try:
        from rag_chain_functions import (
            run_debug_evaluation,
            run_basic_qa_evaluation,
            run_context_evaluation,
            run_custom_evaluation,
            run_comprehensive_evaluation
        )
        
        dataset_name = "RAG_test_LCEL"
        
        print("Choose evaluation type:")
        print("0. Debug evaluation (inspect data structures)")
        print("1. Basic QA evaluation")
        print("2. Context retrieval evaluation")
        print("3. Custom evaluators with Ollama")
        print("4. Comprehensive evaluation (all)")
        print("5. Skip evaluation")
        
        choice = input("Enter choice (0-5): ").strip()
        
        if choice == "0":
            results = run_debug_evaluation(dataset_name)
        elif choice == "1":
            results = run_basic_qa_evaluation(dataset_name)
        elif choice == "2":
            results = run_context_evaluation(dataset_name)
        elif choice == "3":
            results = run_custom_evaluation(dataset_name)
        elif choice == "4":
            results = run_comprehensive_evaluation(dataset_name)
        elif choice == "5":
            print("Skipping evaluation")
            return True
        else:
            print("Invalid choice")
            return False
        
        print(f"\n✅ Evaluation completed!")
        print(f"Results summary: {results.summary if hasattr(results, 'summary') else 'Check Langsmith dashboard for details'}")
        return True
        
    except Exception as e:
        print(f"❌ Error running evaluations: {e}")
        return False

def main():
    """Main setup and execution function"""
    print("🚀 RAG Evaluation Setup with Langsmith and Ollama")
    print("=" * 60)
    
    # Step 1: Check environment setup
    if not setup_environment():
        print("\n❌ Environment setup failed. Please configure Langsmith first.")
        return
    
    # Step 2: Check Ollama connection
    if not check_ollama_connection():
        print("\n❌ Ollama setup failed. Please install and start Ollama with required models.")
        return
    
    # Step 3: Setup documents
    retriever = setup_documents()
    if not retriever:
        print("\n❌ Document setup failed.")
        return
    
    # Step 4: Setup dataset
    dataset = setup_dataset()
    if not dataset:
        print("\n❌ Dataset setup failed.")
        return
    
    # Step 5: Test RAG system
    if not test_rag_system():
        print("\n❌ RAG system test failed.")
        return
    
    # Step 6: Run evaluations
    print("\n🎉 Setup completed successfully!")
    print("\nYou can now:")
    print("1. Run evaluations interactively")
    print("2. Check results in Langsmith dashboard")
    print("3. Customize evaluators in rag_chain_functions.py")
    
    run_eval = input("\nWould you like to run evaluations now? (y/n): ").strip().lower()
    if run_eval == 'y':
        run_evaluations()
    
    print("\n✨ All done! Check your Langsmith project for evaluation results.")

if __name__ == "__main__":
    main()
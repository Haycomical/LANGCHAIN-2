import os
from rag_pipeline import RAGPipeline

# Inject API key securely for this script run
os.environ["GROQ_API_KEY"] = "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"

print("--- Initializing RAG Pipeline ---")
rag = RAGPipeline()

# Ingest if empty
if rag.vector_store is not None and len(rag.vector_store.get()['ids']) == 0:
    print("Ingesting sample FAQs...")
    rag.ingest_faq_json("data/sample_faqs.json")
    print("Ingestion complete.")

print("\n--- Testing RAG Query ---")
question = "What is the Wi-Fi password?"
print(f"User Question: {question}")
try:
    answer = rag.query(question)
    print(f"\nAI Response:\n{answer}")
except Exception as e:
    print(f"\nError occurred: {e}")

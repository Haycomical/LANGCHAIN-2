import os
import json
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Use dotenv if .env file exists
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

class RAGPipeline:
    def __init__(self, persist_dir="./chroma_db", collection_name="company_faq"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.vector_store = None
        self.chain = None
        self.embeddings = None
        
        # We assume GROQ_API_KEY is loaded in environment variables by the time this runs.
        if os.getenv("GROQ_API_KEY"):
            self.embeddings = FastEmbedEmbeddings()
            self.vector_store = Chroma(
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir,
                collection_name=self.collection_name
            )
            self.chain = self.build_qa_chain()
        else:
            print("Skipped AI pipeline initialization due to missing GROQ API Key.")

    def ingest_faq_json(self, file_path: str):
        with open(file_path, 'r', encoding='utf-8') as f:
            faqs = json.load(f)
            
        documents = []
        for faq in faqs:
            content = f"Question: {faq['question']}\nAnswer: {faq['answer']}"
            metadata = {
                "category": faq.get('category', 'general'),
                "question": faq.get('question', '')
            }
            documents.append(Document(page_content=content, metadata=metadata))
            
        self.vector_store.add_documents(documents)
        return len(documents)

    def build_qa_chain(self):
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        
        # Use Llama-3 via Groq for high-speed offline inference
        llm = ChatGroq(model="llama3-8b-8192", temperature=0)
        
        # Strict Prompt to prevent hallucination
        template = """You are a helpful IT/HR AI assistant for the company.
Use ONLY the following context to answer the user's question.
If the context does not contain the answer, say "I cannot find the relevant information in the company FAQ. Please contact support."
Do not make up any information. Keep your answer concise and formatted using Markdown if appropriate.

Context:
{context}

Question: {question}

Answer:"""
        prompt = ChatPromptTemplate.from_template(template)
        
        def format_docs(docs):
            return "\n\n---\n\n".join(doc.page_content for doc in docs)
            
        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return chain

    def query(self, question: str) -> str:
        return self.chain.invoke(question)
        
    def stream_query(self, question: str):
        yield from self.chain.stream(question)

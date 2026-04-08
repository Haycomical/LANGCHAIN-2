from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rag_pipeline import RAGPipeline
import os

app = FastAPI(title="Company RAG Assisant API")

# Mount standard frontend static files
# We will create a static directory for index.html, styles.css, script.js
os.makedirs("static", exist_ok=True)
app.mount("/app", StaticFiles(directory="static"), name="static")

# Singleton instance for pipeline
rag = None

class QueryModel(BaseModel):
    query: str

class IngestModel(BaseModel):
    filepath: str

@app.on_event("startup")
async def startup_event():
    global rag
    # Note: Ensure GROQ_API_KEY is in env before startup
    if not os.getenv("GROQ_API_KEY"):
        print("WARNING: GROQ_API_KEY is not set in environment variables.")
        # We will gracefully allow the server to start, but API routes may error
        
    rag = RAGPipeline()
    
    # Auto-ingest sample faqs on first run if Chroma DB is empty (quick demo start)
    try:
        if rag.vector_store is not None and len(rag.vector_store.get()['ids']) == 0:
            if os.path.exists("data/sample_faqs.json"):
                count = rag.ingest_faq_json("data/sample_faqs.json")
                print(f"Auto-ingested {count} FAQ items.")
    except Exception as e:
        print(f"Startup DB check error: {e}")

@app.get("/")
async def root():
    # Redirect root to our frontend html
    with open("static/index.html", "r", encoding="utf-8") as f:
        html = f.read()
    return HTMLResponse(content=html)

@app.post("/api/chat")
async def chat(request: QueryModel):
    """Answers a question comprehensively without streaming"""
    try:
        response = rag.query(request.query)
        return {"answer": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat/stream")
async def chat_stream(request: QueryModel):
    """Streams the response using Server-Sent Events (SSE) style generator"""
    def generate():
        try:
            for chunk in rag.stream_query(request.query):
                yield chunk
        except Exception as e:
            yield f"Error: {str(e)}"
            
    return StreamingResponse(generate(), media_type="text/event-stream")

@app.post("/api/ingest")
async def ingest(request: IngestModel):
    try:
        count = rag.ingest_faq_json(request.filepath)
        return {"status": "success", "ingested": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

# backend/main.py
import os
import tempfile
import shutil
import json
from typing import List, Optional

import numpy as np
import faiss
import requests
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# LangChain / Ollama embeddings + CSV loader
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import CSVLoader

# -------------------------
# Configuration (env vars)
# -------------------------
OLLAMA_API = os.environ.get("OLLAMA_API", "http://localhost:11434")
GEN_MODEL = os.environ.get("GEN_MODEL", "llama3")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL", "mxbai-embed-large:latest")
TOP_K_QA = int(os.environ.get("TOP_K_QA", 5))
MAX_GEN_TOKENS = int(os.environ.get("MAX_GEN_TOKENS", 512))
TEMPERATURE = float(os.environ.get("TEMP", 0.2))

# -------------------------
# App & CORS
# -------------------------
app = FastAPI(title="FAISS + Ollama RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://localhost:8502", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Global in-memory state
# -------------------------
INDEX = None            # FAISS index
DOCS: List[dict] = []   # stored docs: dicts with content + metadata
EMBED_MODEL = None      # OllamaEmbeddings instance
DIM: Optional[int] = None

# -------------------------
# Pydantic request models
# -------------------------
class SearchRequest(BaseModel):
    query: str
    k: int = 5

class QARequest(BaseModel):
    question: str
    k: int = TOP_K_QA
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None

# -------------------------
# Helpers
# -------------------------
def build_index_from_documents(texts: List[str], embed_model: OllamaEmbeddings):
    """
    Embed the list of texts and build a FAISS IndexFlatL2 index.
    Returns (index, vectors_np)
    """
    # embed (LangChain Ollama method)
    embedded = embed_model.embed_documents(texts)
    vectors = np.array(embedded).astype("float32")
    if vectors.ndim != 2:
        raise RuntimeError("Embeddings must be a 2D array")
    d = vectors.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(vectors)
    return index, vectors

def load_csv_and_build_index(file_path: str):
    """
    Load CSV using CSVLoader (langchain_community), build index and populate DOCS.
    Returns number of documents loaded.
    """
    global INDEX, DOCS, EMBED_MODEL, DIM
    loader = CSVLoader(file_path)
    docs = loader.load()  # list of Document objects with .page_content and .metadata
    texts = [d.page_content for d in docs]
    INDEX, vectors = build_index_from_documents(texts, EMBED_MODEL)
    DIM = vectors.shape[1]
    # store original content + metadata
    DOCS = []
    for d in docs:
        DOCS.append({
            "content": d.page_content,
            "metadata": d.metadata if hasattr(d, "metadata") else {}
        })
    return len(DOCS)

def retrieve_top_k(query: str, k: int = 5):
    """
    Return top-k similar docs from the FAISS index as list of dicts.
    """
    global INDEX, DOCS, EMBED_MODEL, DIM
    if INDEX is None or len(DOCS) == 0:
        raise RuntimeError("Index is empty; upload CSV first.")
    qvec = EMBED_MODEL.embed_query(query)
    qvec = np.array([qvec], dtype=np.float32)
    if qvec.shape[1] != DIM:
        raise RuntimeError(f"Embedding dimension mismatch: index dim={DIM}, query dim={qvec.shape[1]}")
    k = max(1, min(k, len(DOCS)))
    distances, indices = INDEX.search(qvec, k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(DOCS):
            results.append({
                "index": int(idx),
                "distance": float(dist),
                "content": DOCS[idx].get("content", ""),
                "metadata": DOCS[idx].get("metadata", {})
            })
    return results

def call_ollama_generate(prompt: str, model: Optional[str] = None, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
    """
    Call Ollama /api/generate with a prompt. Returns generated string (best-effort).
    """
    model = model or GEN_MODEL
    max_tokens = int(max_tokens or MAX_GEN_TOKENS)
    temperature = float(temperature if temperature is not None else TEMPERATURE)

    url = f"{OLLAMA_API}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,  # CRITICAL: disable streaming to get single JSON response
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature
        }
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        
        # Parse the response
        data = resp.json()
        
        # Ollama's /api/generate returns {"response": "..."} when stream=False
        if isinstance(data, dict) and "response" in data:
            return data["response"]
        
        # Fallback: try to extract text from other possible formats
        if isinstance(data, dict):
            if "choices" in data and isinstance(data["choices"], list):
                texts = []
                for c in data["choices"]:
                    if isinstance(c, dict):
                        texts.append(c.get("content") or c.get("text") or "")
                return "\n".join(t for t in texts if t)
        
        # If all else fails, return the raw text
        return resp.text
        
    except requests.exceptions.JSONDecodeError as e:
        # Handle NDJSON streaming response if stream=False didn't work
        try:
            lines = resp.text.strip().split('\n')
            responses = []
            for line in lines:
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        responses.append(chunk["response"])
            return "".join(responses) if responses else resp.text
        except Exception:
            return f"[Generation failed - JSON decode error: {e}]"
    except Exception as e:
        return f"[Generation failed: {e}]"

# -------------------------
# FastAPI lifecycle: startup
# -------------------------
@app.on_event("startup")
def startup_event():
    global EMBED_MODEL, INDEX, DOCS, DIM
    # Initialize embeddings object (Ollama)
    EMBED_MODEL = OllamaEmbeddings(model=EMBED_MODEL_NAME)
    # Optionally load an example iris.csv if available (same dir)
    example_csv = os.path.join(os.path.dirname(__file__), "iris.csv")
    if os.path.exists(example_csv):
        try:
            count = load_csv_and_build_index(example_csv)
            print(f"Loaded example CSV with {count} documents.")
        except Exception as e:
            print("Could not build index from example CSV:", e)
    else:
        print("No example CSV found at startup. Upload via /upload to build the index.")

# -------------------------
# Endpoints
# -------------------------
@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    """
    Upload a CSV and (re)build the FAISS index in memory.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
    tmpdir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmpdir, file.filename)
    try:
        with open(tmp_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        count = load_csv_and_build_index(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load file: {e}")
    finally:
        try:
            os.remove(tmp_path)
            os.rmdir(tmpdir)
        except Exception:
            pass
    return {"documents_loaded": count}

@app.post("/search")
def search(req: SearchRequest):
    """
    Return top-k similar rows for a query using embeddings + FAISS.
    """
    try:
        top_docs = retrieve_top_k(req.query, k=req.k)
        return JSONResponse(content={"query": req.query, "k": req.k, "results": top_docs})
    except RuntimeError as re:
        raise HTTPException(status_code=400, detail=str(re))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

@app.post("/qa")
def qa_endpoint(req: QARequest):
    """
    RAG-style QA:
      1) retrieve top-k rows
      2) build a prompt containing those rows
      3) call Ollama to generate an answer
    Returns answer, sources and the prompt used.
    """
    if INDEX is None or len(DOCS) == 0:
        raise HTTPException(status_code=400, detail="Index is empty. Upload a CSV via /upload first.")
    try:
        top_docs = retrieve_top_k(req.question, k=req.k)
        # Build context
        context_pieces = []
        for d in top_docs:
            md = d.get("metadata", {})
            md_str = ", ".join(f"{k}:{v}" for k, v in md.items()) if isinstance(md, dict) and md else ""
            # Keep content trimmed if extremely long to avoid huge prompts
            content_trim = d.get("content", "")
            if len(content_trim) > 3000:
                content_trim = content_trim[:3000] + " ... [truncated]"
            context_pieces.append(
                f"---\nROW_INDEX: {d['index']}\nDISTANCE: {d['distance']}\nMETADATA: {md_str}\nCONTENT: {content_trim}\n"
            )
        context_block = "\n".join(context_pieces)
        # Prompt template
        prompt = (
            "You are a helpful assistant that answers the user's question using ONLY the provided context.\n"
            "If the answer is not present in the context, say 'I don't know' and indicate what would be needed.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"QUESTION: {req.question}\n\n"
            "INSTRUCTIONS:\n"
            "- Provide a short answer (1-3 sentences).\n"
            "- Then provide a short justification referencing ROW_INDEX numbers when using context rows.\n"
            "- Do not hallucinate facts not present in the context.\n"
        )
        generated = call_ollama_generate(prompt, model=req.model or GEN_MODEL,
                                         max_tokens=req.max_tokens or MAX_GEN_TOKENS,
                                         temperature=req.temperature if req.temperature is not None else TEMPERATURE)
        return JSONResponse(content={
            "answer": generated,
            "sources": top_docs,
            "prompt": prompt
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QA failed: {e}")

@app.get("/status")
def status():
    return {"documents_loaded": len(DOCS), "index_ready": INDEX is not None, "embed_model": EMBED_MODEL_NAME, "gen_model_default": GEN_MODEL}

# -------------------------
# Run for local debug
# -------------------------
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
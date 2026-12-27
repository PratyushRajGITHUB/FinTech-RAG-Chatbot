
import os
import json
import time
import fitz
import faiss
import numpy as np

from pathlib import Path
from functools import lru_cache

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from google import genai
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
CACHE_DIR = BASE_DIR / "vector_cache"

CACHE_DIR.mkdir(exist_ok=True)

CHUNKS_FILE = CACHE_DIR / "chunks.json"
EMBEDDINGS_FILE = CACHE_DIR / "embeddings.npy"
INDEX_FILE = CACHE_DIR / "faiss.index"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is missing."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

GENERATION_MODEL = "gemini-3.5-flash-lite"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="FinTech RAG Chatbot",
    description="FinTech customer support chatbot using RAG",
    version="1.0"
)

frontend_url = os.getenv("FRONTEND_URL", "")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if frontend_url:
    allowed_origins.append(frontend_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# EMBEDDING MODEL
# ============================================================

@lru_cache(maxsize=1)
def get_embedding_model():

    print("Loading local embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    print("Embedding model loaded.")

    return model


# ============================================================
# PDF LOADING
# ============================================================

def load_pdf_documents():

    documents = []

    if not DOCUMENTS_DIR.exists():
        raise RuntimeError(
            f"Documents folder not found: {DOCUMENTS_DIR}"
        )

    pdf_files = list(
        DOCUMENTS_DIR.glob("*.pdf")
    )

    if not pdf_files:
        raise RuntimeError(
            "No PDF files found inside documents folder."
        )

    print("PDF files found:", len(pdf_files))

    total_pages = 0

    for pdf_path in pdf_files:

        print("Reading:", pdf_path.name)

        pdf = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf):

            text = page.get_text().strip()

            if text:

                documents.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number + 1
                })

            total_pages += 1

        pdf.close()

    print("PDF pages loaded:", total_pages)

    return documents


# ============================================================
# TEXT CHUNKING
# ============================================================

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for document in documents:

        split_texts = splitter.split_text(
            document["text"]
        )

        for text in split_texts:

            chunks.append({
                "text": text,
                "source": document["source"],
                "page": document["page"]
            })

    print("Total chunks created:", len(chunks))

    return chunks


# ============================================================
# LOCAL EMBEDDINGS AND FAISS CACHE
# ============================================================

def create_vector_index(chunks):

    # Reuse saved vectors if available.

    if (
        CHUNKS_FILE.exists()
        and EMBEDDINGS_FILE.exists()
        and INDEX_FILE.exists()
    ):

        print("Loading saved vector cache...")

        with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
            saved_chunks = json.load(file)

        if saved_chunks == chunks:

            embeddings = np.load(
                EMBEDDINGS_FILE
            )

            index = faiss.read_index(
                str(INDEX_FILE)
            )

            print("Saved embeddings loaded.")
            print("FAISS vectors:", index.ntotal)

            return index, saved_chunks

        print("Documents changed. Rebuilding cache...")

    model = get_embedding_model()

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Creating local embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype(
        "float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(embeddings)

    # Save everything so it can be reused.

    with open(CHUNKS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False
        )

    np.save(
        EMBEDDINGS_FILE,
        embeddings
    )

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    print("Local embeddings saved.")
    print("FAISS vectors:", index.ntotal)

    return index, chunks


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

print("Initializing FinTech RAG chatbot...")

documents = load_pdf_documents()

chunks = create_chunks(documents)

index, chunks = create_vector_index(chunks)

print("Knowledge base ready.")


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_documents(question):

    model = get_embedding_model()

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype(
        "float32"
    )

    scores, indices = index.search(
        query_embedding,
        TOP_K
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        chunk = chunks[idx].copy()

        chunk["score"] = float(score)

        results.append(chunk)

    return results


# ============================================================
# GEMINI ANSWER GENERATION
# ============================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the provided documents."
        )

    context_parts = []

    for chunk in retrieved_chunks:

        context_parts.append(
            f"""
Source: {chunk["source"]}
Page: {chunk["page"]}

Content:
{chunk["text"]}
"""
        )

    context = "\n".join(
        context_parts
    )

    prompt = f"""
You are a FinTech customer support assistant.

Answer the user's question using ONLY the information
contained in the supplied document context.

Rules:
1. Do not invent information.
2. Do not use outside knowledge.
3. If the answer is not present in the context,
   clearly say that you could not find it in the documents.
4. Give a clear, helpful answer.
5. Do not invent interest rates, fees, or eligibility rules.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:

        return (
            "Sorry, I couldn't generate an answer. "
            "Please try again."
        )

    return answer.strip()


# ============================================================
# API REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):

    question: str


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def home():

    return {
        "message": "FinTech RAG Chatbot API is running."
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "chunks": len(chunks),
        "vectors": index.ntotal
    }


# ============================================================
# CHAT ENDPOINT
# ============================================================

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:

        return {
            "answer": "Please enter a question.",
            "sources": []
        }

    print("\nUser question:", question)

    retrieved_chunks = retrieve_documents(
        question
    )

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    sources = []

    for chunk in retrieved_chunks:

        source_info = {
            "source": chunk["source"],
            "page": chunk["page"]
        }

        if source_info not in sources:

            sources.append(
                source_info
            )

    print("Answer generated.")

    return {
        "answer": answer,
        "sources": sources
    }

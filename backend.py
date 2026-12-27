
import os
import re
import glob
import numpy as np
import faiss
import fitz

from google import genai
from google.genai import types

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-2.5-flash"

DOCUMENT_FOLDER = "documents"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="FinTech RAG Chatbot",
    description="FinTech customer support chatbot using RAG",
    version="1.0"
)

origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

frontend_url = os.getenv("FRONTEND_URL")

if frontend_url:
    origins.append(frontend_url.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000
    )


# ============================================================
# LOAD PDF DOCUMENTS
# ============================================================

def load_documents():

    documents = []

    pdf_files = glob.glob(
        os.path.join(DOCUMENT_FOLDER, "*.pdf")
    )

    if not pdf_files:
        raise RuntimeError(
            "No PDF files found inside documents folder."
        )

    print("Loading PDF documents...")

    for pdf_path in pdf_files:

        pdf_name = os.path.basename(pdf_path)

        pdf = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text")

            if page_text.strip():

                documents.append({
                    "text": page_text,
                    "source": pdf_name,
                    "page": page_number
                })

        pdf.close()

    print("PDF pages loaded:", len(documents))

    return documents


# ============================================================
# SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []

    for document in documents:

        split_texts = splitter.split_text(
            document["text"]
        )

        for chunk_text in split_texts:

            chunks.append({
                "text": chunk_text,
                "source": document["source"],
                "page": document["page"]
            })

    print("Total chunks created:", len(chunks))

    return chunks


# ============================================================
# HOSTED GEMINI EMBEDDING FUNCTION
# ============================================================

def get_embedding(text, task_type):

    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    vector = np.array(
        result.embeddings[0].values,
        dtype="float32"
    )

    # Normalize vectors for cosine similarity
    norm = np.linalg.norm(vector)

    if norm > 0:
        vector = vector / norm

    return vector


# ============================================================
# CREATE FAISS VECTOR INDEX
# ============================================================

def create_vector_index(chunks):

    print("Creating embeddings using Gemini API...")

    embeddings = []

    for i, chunk in enumerate(chunks):

        vector = get_embedding(
            chunk["text"],
            "RETRIEVAL_DOCUMENT"
        )

        embeddings.append(vector)

        if (i + 1) % 10 == 0:
            print(
                f"Embedded {i + 1}/{len(chunks)} chunks"
            )

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("FAISS vectors stored:", index.ntotal)

    return index


# ============================================================
# LOAD DOCUMENTS AND BUILD INDEX
# ============================================================

print("Starting FinTech RAG chatbot...")

documents = load_documents()

chunks = create_chunks(documents)

index = create_vector_index(chunks)

print("Chatbot is ready!")


# ============================================================
# RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_context(question, top_k=TOP_K):

    query_embedding = get_embedding(
        question,
        "RETRIEVAL_QUERY"
    )

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    retrieved_chunks = []

    for score, chunk_index in zip(
        scores[0],
        indices[0]
    ):

        if chunk_index == -1:
            continue

        chunk = chunks[chunk_index]

        retrieved_chunks.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "score": float(score)
        })

    return retrieved_chunks


# ============================================================
# FORMAT CURRENCY
# ============================================================

def fix_currency_format(answer):

    answer = re.sub(
        r"(?<![A-Za-z])I(?=\s*\d)",
        "₹",
        answer
    )

    return answer


# ============================================================
# GENERATE GROUNDED ANSWER
# ============================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "I could not find relevant information "
            "in the provided documents."
        )

    context = ""

    for chunk in retrieved_chunks:

        context += (
            f"\nSource: {chunk['source']}\n"
            f"Page: {chunk['page']}\n"
            f"Content: {chunk['text']}\n"
            f"{'-' * 50}\n"
        )

    prompt = f"""
You are a helpful FinTech customer support assistant.

Answer the user's question using ONLY the information
provided in the context below.

IMPORTANT RULES:

1. Do not invent facts, rates, fees, benefits or policies.
2. If the answer is not available in the context,
   clearly say that you could not find the information
   in the provided documents.
3. Keep the answer clear and helpful.
4. Include the source PDF filename and page number
   when providing factual information.
5. Do not use outside knowledge.
6. Preserve the correct currency symbols and numbers.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    answer = response.text.strip()

    answer = fix_currency_format(answer)

    return answer


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "FinTech RAG Chatbot API is running",
        "status": "success"
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "faiss_vectors": index.ntotal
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

    print("\n" + "=" * 60)
    print("Customer Question:", question)
    print("=" * 60)

    try:

        retrieved_chunks = retrieve_context(
            question,
            top_k=TOP_K
        )

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        sources = []

        for chunk in retrieved_chunks:

            source_info = {
                "source": chunk["source"],
                "page": chunk["page"],
                "score": chunk["score"]
            }

            if source_info not in sources:
                sources.append(source_info)

        print("Answer generated successfully.")

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception as e:

        print("Chat error:", str(e))

        return {
            "answer": (
                "Sorry, an error occurred while processing "
                "your question. Please try again."
            ),
            "sources": []
        }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000)),
        reload=False
    )

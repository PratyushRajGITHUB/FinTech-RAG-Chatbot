
import os
import re
import fitz
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-3.5-flash-lite"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 5

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY is missing. "
        "Set your Gemini API key in the terminal."
    )

client = genai.Client(api_key=api_key)


# ============================================================
# LOAD PDF DOCUMENTS
# ============================================================

documents = []

print("Loading PDF documents...")

for pdf_file in PDF_FOLDER.glob("*.pdf"):

    pdf = fitz.open(pdf_file)

    for page_number, page in enumerate(pdf):

        text = page.get_text("text").strip()

        if text:
            documents.append({
                "source": pdf_file.name,
                "page": page_number + 1,
                "text": text
            })

    pdf.close()

print("PDF pages extracted:", len(documents))


# ============================================================
# SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chunks = []

for document in documents:

    split_texts = splitter.split_text(document["text"])

    for chunk_text in split_texts:

        chunks.append({
            "source": document["source"],
            "page": document["page"],
            "text": chunk_text
        })

print("Text chunks created:", len(chunks))


# ============================================================
# CREATE EMBEDDINGS
# ============================================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

chunk_texts = [chunk["text"] for chunk in chunks]

embeddings = embedding_model.encode(
    chunk_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")


# ============================================================
# CREATE FAISS VECTOR INDEX
# ============================================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)

print("FAISS vectors stored:", index.ntotal)
print("Chatbot is ready!")


# ============================================================
# RUPEE CURRENCY FORMATTING
# ============================================================

def fix_currency_format(answer):

    # Replace OCR/text-rendered I before a numeric amount with ₹
    answer = re.sub(
        r"(?<![A-Za-z])I(?=\s*\d)",
        "₹",
        answer
    )

    return answer


# ============================================================
# RETRIEVE RELEVANT DOCUMENT CHUNKS
# ============================================================

def retrieve_chunks(question):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    scores, indices = index.search(
        question_embedding,
        TOP_K
    )

    retrieved = []

    for idx in indices[0]:

        if idx >= 0:

            retrieved.append(chunks[idx])

    # Additional keyword matching

    question_words = set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            question.lower()
        )
    )

    for chunk in chunks:

        chunk_words = set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                chunk["text"].lower()
            )
        )

        overlap = len(
            question_words.intersection(chunk_words)
        )

        if overlap >= 3 and chunk not in retrieved:

            retrieved.append(chunk)

        if len(retrieved) >= 10:
            break

    return retrieved


# ============================================================
# CHATBOT FUNCTION
# ============================================================

def fintech_chatbot_with_sources(question):

    question = question.strip()

    if not question:

        return "Please enter a question.", []

    retrieved_chunks = retrieve_chunks(question)

    if not retrieved_chunks:

        return (
            "I could not find the information "
            "in the provided documents."
        ), []

    context = ""

    for chunk in retrieved_chunks:

        context += (
            "\nSource: "
            + chunk["source"]
            + ", Page: "
            + str(chunk["page"])
            + "\n"
            + chunk["text"]
            + "\n"
        )

    prompt = f"""
You are FinBase's customer support assistant.

Answer the customer's question using ONLY the information
provided in the document context below.

Rules:
1. Do not invent information.
2. If the answer is not present in the context,
   say that you could not find it in the provided documents.
3. Give a clear and helpful answer.
4. Preserve important numbers, interest rates and conditions.
5. Use ₹ for Indian Rupee amounts.
6. Do not mention unrelated information.
7. Do not provide citations inside the answer.
   Sources are returned separately by the application.

DOCUMENT CONTEXT:
{context}

CUSTOMER QUESTION:
{question}

ANSWER:
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if response.text:

            answer = response.text.strip()

            # Fix currency formatting before returning the answer
            answer = fix_currency_format(answer)

            sources = []

            for chunk in retrieved_chunks:

                source_info = {
                    "source": chunk["source"],
                    "page": chunk["page"]
                }

                if source_info not in sources:

                    sources.append(source_info)

            return answer, sources

        return (
            "I could not generate a response. "
            "Please try asking your question again."
        ), []

    except Exception as error:

        print("Gemini error:", error)

        return (
            "An error occurred while generating the answer. "
            "Please try again."
        ), []


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="FinBase FinTech Chatbot",
    description="PDF-based RAG customer support assistant",
    version="1.0"
)


# ============================================================
# CORS CONFIGURATION FOR REACT
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):

    question: str


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
def home():

    return {
        "message": "FinTech Chatbot API is running!"
    }


# ============================================================
# CHAT ENDPOINT
# ============================================================

@app.post("/chat")
def chat(request: ChatRequest):

    answer, sources = fintech_chatbot_with_sources(
        request.question
    )

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources
    }


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=False
    )

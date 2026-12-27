
import os
import time
from pathlib import Path

import fitz
import faiss
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from google import genai


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "documents"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Please set your Gemini API key."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)


# ==========================================
# 2. READ PDF DOCUMENTS
# ==========================================

documents = []

print("Reading PDF documents...")

for pdf_file in PDF_FOLDER.glob("*.pdf"):

    pdf = fitz.open(pdf_file)

    for page_number, page in enumerate(pdf):

        text = page.get_text().strip()

        if text:

            documents.append({
                "source": pdf_file.name,
                "page": page_number + 1,
                "text": text
            })

    pdf.close()

print("Total PDF pages extracted:", len(documents))


if not documents:
    raise RuntimeError(
        "No PDF documents found. Check the documents folder."
    )


# ==========================================
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = []

for document in documents:

    split_texts = text_splitter.split_text(document["text"])

    for chunk_text in split_texts:

        chunks.append({
            "source": document["source"],
            "page": document["page"],
            "text": chunk_text
        })

print("Total text chunks created:", len(chunks))


# ==========================================
# 4. CREATE EMBEDDINGS
# ==========================================

print("Creating embeddings...")

chunk_texts = [chunk["text"] for chunk in chunks]

embeddings = embedding_model.encode(
    chunk_texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

embeddings = np.array(embeddings).astype("float32")

print("Embedding shape:", embeddings.shape)


# ==========================================
# 5. CREATE FAISS VECTOR DATABASE
# ==========================================

print("Creating FAISS vector index...")

vector_dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(vector_dimension)

index.add(embeddings)

print("Total vectors stored:", index.ntotal)


# ==========================================
# 6. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ==========================================

def retrieve_context(question, top_k=5):

    question_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    scores, indices = index.search(
        question_embedding,
        top_k
    )

    retrieved_chunks = []

    for idx in indices[0]:

        if idx >= 0:

            retrieved_chunks.append(chunks[idx])

    return retrieved_chunks


# ==========================================
# 7. GENERATE ANSWER USING GEMINI
# ==========================================

# ==========================================
# 7. GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:
        context += (
            f"\nSource: {chunk['source']}"
            f"\nPage: {chunk['page']}"
            f"\nContent: {chunk['text']}\n"
        )

    prompt = f"""
You are a helpful FinTech customer support assistant.

Answer the user's question using the information
provided in the PDF document context below.

IMPORTANT RULES:
1. Read all the provided context carefully.
2. If the context contains information relevant to the
   question, answer clearly using that information.
3. Do not say information is missing if the context
   actually contains the answer.
4. Do not invent facts that are not in the documents.
5. If the context genuinely does not contain the answer,
   respond with:
   "I could not find the information in the provided documents."
6. Use simple, clear language.
7. Provide a useful explanation, not just one sentence,
   whenever the documents support it.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    for attempt in range(3):

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt
            )

            return response.text.strip()

        except Exception as e:

            print("Gemini API error:", e)

            if attempt < 2:
                time.sleep(2)

    return "Sorry, I am unable to generate an answer right now."


# ==========================================
# 8. CHATBOT WITH SOURCE REFERENCES
# ==========================================

def fintech_chatbot_with_sources(question):

    retrieved_chunks = retrieve_context(question)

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
            sources.append(source_info)

    return answer, sources


# ==========================================
# 9. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="FinTech Customer Support API",
    description="RAG chatbot using FinTech PDF documents",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():

    return {
        "message": "FinTech Chatbot API is running!"
    }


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

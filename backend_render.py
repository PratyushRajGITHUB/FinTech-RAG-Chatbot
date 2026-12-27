
import os
import fitz
import numpy as np

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from google import genai

app = FastAPI(title="FinTech RAG Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GENERATION_MODEL = os.getenv(
    "GENERATION_MODEL", "gemini-3.5-flash-lite"
)

client = genai.Client(api_key=GEMINI_API_KEY)

documents = []
vectorizer = None
document_vectors = None


def load_documents():
    global documents, vectorizer, document_vectors

    documents = []
    folder = "documents"

    for filename in os.listdir(folder):
        if not filename.lower().endswith(".pdf"):
            continue

        path = os.path.join(folder, filename)
        pdf = fitz.open(path)

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()

            if not text:
                continue

            chunk_size = 500
            overlap = 100
            start = 0

            while start < len(text):
                chunk = text[start:start + chunk_size]

                if chunk.strip():
                    documents.append({
                        "text": chunk,
                        "source": filename,
                        "page": page_number
                    })

                start += chunk_size - overlap

        pdf.close()

    if not documents:
        raise RuntimeError("No PDF text found in documents folder")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True
    )

    document_vectors = vectorizer.fit_transform(
        [doc["text"] for doc in documents]
    )

    print(f"Loaded {len(documents)} document chunks")


@app.on_event("startup")
def startup_event():
    load_documents()


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "FinTech RAG Chatbot API is running"}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "documents_loaded": len(documents)
    }


@app.post("/chat")
def chat(request: ChatRequest):
    question = request.question.strip()

    if not question:
        return {
            "answer": "Please enter a question.",
            "sources": []
        }

    query_vector = vectorizer.transform([question])

    scores = (query_vector @ document_vectors.T).toarray()[0]

    top_indices = np.argsort(scores)[::-1][:5]

    retrieved = [
        documents[i]
        for i in top_indices
        if scores[i] > 0
    ]

    if not retrieved:
        return {
            "answer": "I could not find this information in the provided documents.",
            "sources": []
        }

    context = "\n\n".join(
        f"Source: {doc['source']}, Page: {doc['page']}\n{doc['text']}"
        for doc in retrieved
    )

    prompt = f"""
You are a FinTech customer support chatbot.

Answer the user's question using ONLY the information in the
provided document context.

Rules:
- Do not invent facts or financial information.
- If the answer is not in the context, say:
  "I could not find this information in the provided documents."
- Give a clear and helpful answer.
- Do not claim information that the documents do not support.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        answer = response.text

    except Exception as e:
        print("Gemini error:", str(e))
        answer = "Sorry, I could not generate an answer right now."

    sources = [
        {
            "source": doc["source"],
            "page": doc["page"]
        }
        for doc in retrieved
    ]

    return {
        "answer": answer,
        "sources": sources
    }

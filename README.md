# FinTech RAG Chatbot

A full-stack AI-powered customer support chatbot that answers FinTech questions using information retrieved from a collection of PDF reference documents. It uses Retrieval-Augmented Generation (RAG) to provide document-grounded answers and display source citations.

## Live Demo

- **Web application:** https://fin-tech-rag-chatbot.vercel.app/
- **Backend API:** https://fintech-rag-chatbot.onrender.com/
- **API health check:** https://fintech-rag-chatbot.onrender.com/health
- **Interactive API documentation:** https://fintech-rag-chatbot.onrender.com/docs
- **GitHub repository:** https://github.com/PratyushRajGITHUB/FinTech-RAG-Chatbot

> The Render free service may take a short time to wake up after inactivity.

## Features

- Loads and extracts text from the six provided PDF documents.
- Splits document text into overlapping chunks for retrieval.
- Retrieves relevant text passages for a user's question.
- Uses Google Gemini to generate an answer based on retrieved context.
- Returns source PDF names and page numbers with the answer.
- Includes an instruction to abstain when the retrieved documents do not support an answer.
- Provides a React web chat interface backed by a FastAPI REST API.
- Deployed frontend and backend are hosted separately.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React, Vite, JavaScript |
| Backend API | Python, FastAPI, Uvicorn, Pydantic |
| PDF text extraction | PyMuPDF |
| Text chunking | Custom overlapping text chunks |
| Deployed retrieval | Scikit-learn TF-IDF vectorizer and sparse similarity scoring |
| Answer generation | Google Gemini API (`google-genai`) |
| Frontend hosting | Vercel |
| Backend hosting | Render |

### Deployment and local implementation note

The lightweight deployed backend is `backend_render.py`. It uses TF-IDF retrieval to stay within the memory limit of the Render free instance.

The local `backend.py` is a separate implementation that uses SentenceTransformer embeddings and FAISS. These are different retrieval implementations; the live deployment currently uses the TF-IDF version.

## RAG Workflow

1. **PDF ingestion:** Read the PDF files in the `documents/` directory and extract text page by page.
2. **Chunking:** Split extracted text into chunks of approximately 500 characters with 100 characters of overlap. Store each chunk's filename and page number as metadata.
3. **Indexing:** Fit a TF-IDF vectorizer on the document chunks and create sparse document vectors.
4. **Question processing:** Convert the user's question to a TF-IDF vector.
5. **Retrieval:** Score document chunks against the question and select up to five relevant chunks.
6. **Context construction:** Pass the selected chunks, document names, and page numbers to Gemini.
7. **Answer generation:** Ask Gemini to answer only from the supplied context and to state when the documents do not contain the answer.
8. **Source display:** Return the answer and retrieved source references to the frontend for display.

## Repository Structure

```text
FinTech-Chatbot/
├── backend.py               # Local RAG backend (SentenceTransformer + FAISS)
├── backend_render.py        # Lightweight deployed backend (TF-IDF + Gemini)
├── requirements.txt         # Local backend dependencies
├── requirements-render.txt  # Lightweight Render dependencies
├── documents/               # Six PDF knowledge-base documents
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # React chat UI and API request
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── ...
├── notebook/                # Project development notebook
└── README.md
```

## Run Locally

### Prerequisites

- Python 3.10 or newer
- Node.js and npm
- A Google Gemini API key
- Git

### 1. Clone the repository

```bash
git clone https://github.com/PratyushRajGITHUB/FinTech-RAG-Chatbot.git
cd FinTech-RAG-Chatbot
```

### 2. Configure the Gemini API key

PowerShell:

```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

Linux/macOS:

```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

Keep the API key private. Do not commit it to GitHub or place it in frontend code.

### 3. Install and run the backend

For the lightweight backend:

```bash
pip install -r requirements-render.txt
uvicorn backend_render:app --host 127.0.0.1 --port 8001 --reload
```

The API will be available at `http://127.0.0.1:8001/` and its Swagger documentation at `http://127.0.0.1:8001/docs`.

For the local SentenceTransformer + FAISS implementation, install `requirements.txt` and run:

```bash
uvicorn backend:app --host 127.0.0.1 --port 8001 --reload
```

### 4. Install and run the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local Vite URL shown in the terminal (normally `http://localhost:5173`).

The frontend's API URL should point to the backend you are running. The deployed frontend calls the Render API.

## API

### `GET /`

Returns a basic API status message.

### `GET /health`

Returns the service status and the number of loaded document chunks.

Example:

```json
{
  "status": "healthy",
  "documents_loaded": 1330
}
```

### `POST /chat`

Request:

```json
{
  "question": "What is the interest rate for a 1-year Fixed Deposit?"
}
```

Response shape:

```json
{
  "answer": "The regular interest rate is ...",
  "sources": [
    {
      "source": "sample_1.pdf",
      "page": 10
    }
  ]
}
```

The exact answer and returned source list depend on retrieval and model output.

## Evaluation and Testing

The following are **manual functional checks** performed during development and deployment. They are not a large benchmark dataset or statistically measured accuracy scores.

| Test case | Expected behavior | Observed result | Status |
|---|---|---|---|
| Fixed Deposit interest-rate question | Answer using the PDF's stated rates and cite relevant PDF pages | Live app returned 7.50% p.a. for regular customers and 8.00% p.a. for senior citizens, with `sample_1.pdf` page citations | Pass |
| Question about a KYC update when the information is not available in the supplied context | Say the information cannot be found instead of inventing instructions | Test response indicated the requested information was unavailable and included document references | Pass |
| Question about an unsupported or unknown process | Abstain or clearly state that the documents do not provide the answer | Test response declined to provide unsupported details | Pass |
| Backend health check | Return healthy status and loaded chunk count | Render `/health` returned a healthy response; 1,330 chunks were loaded | Pass |
| Public frontend-to-backend integration | Submit a question through the deployed React site and receive an answer with sources | Live Vercel website returned an answer and PDF page citations through the Render API | Pass |

### Evaluation limitations and future improvements

- Current evaluation is a small, manually tested set of representative questions.
- No formal Recall@K, precision, F1, faithfulness, or latency benchmark has been calculated.
- TF-IDF is keyword-oriented and may miss some semantically phrased questions.
- Source citations currently identify retrieved PDF chunks; they should be checked against the answer to ensure each citation directly supports every factual claim.
- Further evaluation could use a labeled question-and-answer set, measure retrieval relevance and citation correctness, and test more out-of-scope questions.

## Deployment

- **Frontend:** Vercel, deployed from the `frontend/` directory.
- **Backend:** Render, started with:

```bash
uvicorn backend_render:app --host 0.0.0.0 --port $PORT
```

- **Render build command:**

```bash
pip install -r requirements-render.txt
```

- **Live frontend:** https://fin-tech-rag-chatbot.vercel.app/
- **Live backend:** https://fintech-rag-chatbot.onrender.com/

## Security

- The Gemini API key is stored as a backend environment variable.
- Never commit API keys or secrets to the repository.
- The chatbot is a document Q&A demonstration, not a substitute for official financial advice. Users should verify financial details with the source documents and the institution.

## Author

**Pratyush Raj**

Project developed as part of the Python Full Stack Developer assignment.

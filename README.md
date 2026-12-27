# FinTech Customer Support Chatbot using RAG

## Project Overview
This project is an AI-powered FinTech customer support chatbot that answers customer queries using information extracted from six PDF reference documents.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant document content and generate context-based answers using Google Gemini. The chatbot also provides source citations, including PDF filenames and page numbers, to improve transparency and reliability.

## Features
- Answers FinTech customer questions using PDF knowledge sources
- Retrieves relevant document chunks using semantic search
- Generates natural-language responses using Google Gemini
- Displays PDF source citations and page numbers
- Avoids generating answers when relevant information is not found
- React-based chatbot interface
- FastAPI backend with REST API

## Technology Stack
- Python
- FastAPI
- React
- Vite
- Google Gemini API
- Sentence Transformers
- FAISS Vector Database
- PyMuPDF
- LangChain Text Splitter
- Ngrok (development testing)

## RAG Architecture
1. Load the six PDF reference documents.
2. Extract text and page-level metadata.
3. Split the extracted text into smaller chunks.
4. Generate embeddings using Sentence Transformers.
5. Store embeddings in a FAISS vector index.
6. Convert the user's question into an embedding.
7. Retrieve the top relevant document chunks.
8. Pass retrieved context to Google Gemini.
9. Generate a grounded answer with source references.
10. Display the answer and citations in the React frontend.

## Evaluation

| Test Question | Expected Behavior | Actual Result | Status |
|---|---|---|---|
| What is a Fixed Deposit? | Answer using document content and provide citations | Relevant FD explanation with PDF citations | Pass |
| How do I update my KYC details? | Abstain if information is unavailable | Reports that information was not found | Pass |
| What is the process for something not mentioned in the documents? | Avoid unsupported answers | Politely reports missing information | Pass |

Initial manual testing indicates that the chatbot retrieves relevant content, provides source references, and abstains when it cannot find an answer.

## Running the Frontend

Navigate to the frontend directory:

```bash
cd frontend
npm install
npm run dev
```

Open the local development URL provided by Vite, usually:

http://localhost:5173

## Backend API

### GET /
Checks whether the FastAPI application is running.

### POST /chat

Example request:

```json
{
  "question": "What is a Fixed Deposit?"
}
```

The API returns the question, generated answer, and source document references.

## Future Improvements
- Add automated retrieval and answer evaluation
- Improve source citation accuracy
- Deploy the frontend and backend publicly
- Add better error handling and loading indicators
- Improve document extraction and currency formatting

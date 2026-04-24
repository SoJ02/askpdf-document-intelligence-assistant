# AskPDF - LLM-Powered Multi-PDF Q&A Assistant

AskPDF is a Streamlit application that allows users to upload multiple PDF files and ask natural-language questions grounded in document content.

It combines:

- document parsing,
- chunking and semantic retrieval,
- Gemini-based answer generation,
- response analytics and visualization.

## What problem it solves

Reading long PDFs manually is slow and repetitive.  
AskPDF provides retrieval-augmented question answering so users can quickly extract relevant information from one or more documents without scanning every page.

## Core Features

- Multi-PDF upload and combined document indexing
- Semantic search with embeddings + FAISS
- Gemini-based contextual answer generation
- Guardrail prompting ("answer only from provided context")
- Session-level response analytics:
  - word count trends,
  - sentiment score estimates,
  - lexical diversity tracking.

## Architecture

```text
PDF Upload -> Text Extraction -> Chunking -> Embeddings -> FAISS Index
                                                |
User Question -> Similarity Search -> Context + Prompt -> Gemini -> Answer
                                                |
                                  Response Analytics + Charts
```

## Tech Stack

- Streamlit (UI)
- LangChain
- Google Gemini (`google-generativeai`, `langchain_google_genai`)
- FAISS (`faiss-cpu`)
- PyPDF2
- pandas + matplotlib
- NLTK (VADER sentiment)

## Setup

### 1) Create environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Configure API key

Create `.env` file in project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

Get key from: [Google AI Studio](https://aistudio.google.com/app/apikey)

## Run the app

```bash
streamlit run app.py
```

Then:

1. Upload one or more PDFs in the sidebar
2. Click **Submit & Process**
3. Ask questions in natural language
4. Review generated answers and analytics section

## Implementation Notes

- Text chunking uses a recursive splitter (`chunk_size=10000`, `chunk_overlap=1000`)
- Embeddings are generated with `models/embedding-001`
- FAISS index is persisted locally as `faiss_index`
- LLM chain uses a custom prompt template to avoid hallucinated responses

## Current Limitations

- Index is rebuilt per upload session
- No persistent multi-user document store
- OCR for scanned/image-only PDFs is not included
- Prompting is single-turn retrieval-focused (limited conversational memory)

## Practical Improvements (Roadmap)

- add document-level citations and page references,
- support persistent vector databases,
- add OCR fallback for scanned documents,
- add authentication and per-user workspaces,
- package as API backend for enterprise document workflows.

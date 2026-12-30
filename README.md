<div align="center">

# Conversational RAG Chatbot - Memory-Aware PDF Q&A

**A Retrieval-Augmented Generation web application built with LangChain, ChromaDB, HuggingFace Embeddings, and Groq to chat with PDFs**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG%20Memory-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00?style=for-the-badge&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLM%20Synthesis-F55036?style=for-the-badge&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

</div>

---

![Conversational RAG Chatbot System Architecture](Conversational-RAG-Chatbot.jpg)

> **Live Deployments:**
> * **Interactive Streamlit App:** [conversational-rag-chatbot-pdf.streamlit.app](https://conversational-rag-chatbot-pdf.streamlit.app/)

---

## Verified scope and validation

- **Functional / data scope:** Accepts uploaded PDFs, maintains conversational history and retrieves document chunks before answering; see [app.py](app.py) and [rag_core.py](rag_core.py). Corpus size depends on user uploads, so there is no fixed bundled evaluation dataset.
- **Automated validation:** 8 pytest tests passed ([GitHub Actions run, 2026-12-18](https://github.com/Shashank17singh/Conversational-RAG-Chatbot/actions/runs/50376085808), commit `4b3579b`). No measured statement or branch coverage percentage was verified.
- **Measurement limits:** No recorded answer-quality evaluation, end-to-end latency, or throughput benchmark was found. Retrieval grounding reduces risk but does not guarantee hallucination-free answers.

## Overview

Conversational RAG Chatbot turns dense, static PDF documents into interactive conversational partners. Leveraging LangChain orchestration, Hugging Face embeddings, ChromaDB vector indexing, and Groq LLM inference, the system reformulates user questions based on conversation history and retrieves semantically relevant context chunks to generate answers grounded in retrieved context.

---

## Architecture Overview

```mermaid
graph TD
    subgraph "Data Ingestion (Offline)"
    A[PDF Document] -->|PyPDFLoader| B(Text Extraction)
    B -->|RecursiveCharacterTextSplitter| C(Text Chunks)
    C -->|HuggingFace Embeddings| D[(ChromaDB Vector Store)]
    end

    subgraph "Conversational Retrieval (Online)"
    E[User Query] -->|Embed| F(HuggingFace Embeddings)
    F -->|Similarity Search| D
    D -->|Top-K Context| G{LangChain Prompt Template}
    H[(Chat History)] --> G
    E --> G
    G -->|Augmented Prompt| I(Groq LLM)
    I --> J[Streamlit Chat UI]
    end

    classDef io fill:#f9f0ff,stroke:#8a2be2,stroke-width:2px,color:#000;
    classDef core fill:#e1f5fe,stroke:#0288d1,stroke-width:2px,color:#000;
    classDef logic fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,color:#000;

    class A,J io;
    class B,C,E,F,H core;
    class D,G,I logic;
```

```
PDF Upload
   │
   ▼
PyPDFLoader ──► RecursiveCharacterTextSplitter
   │
   ▼
HuggingFace Embeddings (all-MiniLM-L6-v2)
   │
   ▼
ChromaDB Vector Store
   │
   ├──────────────┬──────────────┐
   │              │              │
Retriever   Chat History         │
   │              │              │
   └──────┬───────┘              │
          ▼                      │
History-Aware Retriever (LangChain)
          │
          ▼
Groq LLM (openai/gpt-oss-20b)
          │
          ▼
     Final Grounded Answer
```

---

## Features

| Feature | Description |
| ------- | ----------- |
| **Multi-PDF Upload** | Ingest and search across single or multiple PDF documents simultaneously |
| **Conversational Memory** | Preserves context across multi-turn dialogues by reformulating ambiguous follow-ups |
| **Local Embedding Pipeline** | Uses Hugging Face `all-MiniLM-L6-v2` embeddings for private vector representations |
| **ChromaDB Indexing** | Fast, local vector store management with similarity search scoring |
| **Hosted LLM Inference** | Generation powered by Groq cloud endpoints |
| **Session Isolation** | Clean per-session chat history separation inside Streamlit |

---

## Technology Stack

| Component | Technology |
| --------- | ---------- |
| Frontend UI | Streamlit |
| LLM Provider | Groq API |
| Embedding Model | Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Store | ChromaDB |
| Orchestration Framework | LangChain |
| PDF Extraction | PyPDFLoader / pypdf |
| Testing & Linting | pytest, ruff |

---

## Project Structure

```
Conversational-RAG-Chatbot/
├── app.py              # Streamlit frontend and session management
├── rag_core.py         # RAG pipeline: document chunking, indexing, and history-aware chains
├── tests/
│   ├── conftest.py     # Test fixtures and mock setups
│   └── test_rag_core.py# Unit tests for text splitting and retrieval logic
├── Dockerfile          # Container build definition
├── requirements.txt    # Production dependencies
└── README.md
```

---

## Setup and Installation

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com/keys)

### 1. Clone the repository

```bash
git clone https://github.com/Shashank17singh/Conversational-RAG-Chatbot.git
cd Conversational-RAG-Chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and supply your credentials:
# GROQ_API_KEY=your_api_key_here
```

### 4. Run the application

```bash
streamlit run app.py
```

---

## Running the Tests

Run the test suite using pytest:

```bash
pytest
```

Run static code analysis and linting:

```bash
ruff check .
```

---

## Deployment

The application is containerized and deployable to any Docker host or cloud container runtime:

```bash
docker build -t conversational-rag-chatbot .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key conversational-rag-chatbot
```

Live deployment is hosted on Streamlit Community Cloud at [conversational-rag-chatbot-pdf.streamlit.app](https://conversational-rag-chatbot-pdf.streamlit.app/).

---

## Operational Considerations & Limitations

- **Vector Persistence**: In-memory vector indices are bound to the active user session; persistent enterprise deployments should connect an external managed vector store (e.g. pgvector, Pinecone, or Qdrant).
- **Document Preprocessing**: Scanned documents or multi-column PDFs without embedded text streams require optical character recognition (OCR) layout analysis prior to chunking and embedding.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

# KnowledgeOS: Enterprise Knowledge Intelligence System

A Generative AI application that answers natural language questions about your PDFs, images and CSV files through a single, upload-driven Streamlit interface.

## Features

### Document Q&A
- Upload a PDF (up to 200 MB) and ask questions in plain English
- Hybrid retrieval: BM25 and FAISS semantic search, fused with Reciprocal Rank Fusion (RRF)
- Maximum Marginal Relevance (MMR) reranking for diverse context
- Page-level source citations
- Faithfulness and context match scores for each answer
- Answers restricted to document content, with a "not available" reply for unrelated questions

### Image Search
- CLIP (ViT-B/32) vision embeddings
- Text extraction with Tesseract OCR
- Captioning with Salesforce BLIP
- Question answering over the caption and OCR text using an LLM

### Data Analysis
- Upload a CSV, which is converted to SQLite
- Natural language to schema-aware SQL, with up to 2 retries
- SELECT-only validation to block data modification
- Result table with a plain English summary

### Conversation Memory
- Keeps the last 5 turns per session
- Logs messages to `CHAT-LOGS.json`

## How It Works

```
PDF -> Extract -> Clean -> Chunk (450 tokens, 80 overlap) -> BGE Embeddings -> FAISS
                                                                                 |
Query -> BM25 + FAISS -> RRF (k=60) -> MMR (λ=0.7) -> LLaMA 3.3-70B -> Evaluation
```

## Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit 1.35 |
| Language | Python 3.12 |
| LLM | LLaMA 3.3-70B via Groq API |
| Text embeddings | BGE-small-en-v1.5 |
| Vector search | FAISS (IndexFlatIP) |
| Keyword search | BM25Okapi |
| Vision | CLIP, BLIP, Tesseract OCR |
| Database | SQLite |
| PDF parsing | PyPDF |

## Getting Started

### Prerequisites
- Python 3.12
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on your system
- A [Groq API key](https://console.groq.com)

Install Tesseract:

```bash
# Ubuntu / Debian
sudo apt install tesseract-ocr

# macOS
brew install tesseract
```

### Installation

```bash
git clone <your-repository-url>
cd Week7_v2

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

### Run

```bash
streamlit run src/deployment/app.py
```

Open `http://localhost:8501` in your browser.

## Usage

1. Choose a mode in the sidebar: **Document Q&A**, **Image Search** or **Data Analysis**.
2. Upload your file.
3. For images, click **Index Images**. For CSV files, click **Load Data**.
4. Ask your question.
5. Use **Clear Chat** to reset the conversation.

## Project Structure

```
Week7_v2/
├── .env
├── requirements.txt
├── README.md
├── CHAT-LOGS.json
└── src/
    ├── pipelines/      # live_ingest.py, ingest.py
    ├── retriever/      # live_retriever.py, image_search.py, mmr.py, reranker.py
    ├── generator/      # llm_client.py, sql_generator.py
    ├── evaluation/     # rag_eval.py
    ├── memory/         # memory_store.py
    ├── utils/          # schema_loader.py
    ├── embeddings/     # embedder.py, clip_embedder.py
    ├── deployment/     # app.py (entry point)
    └── data/           # raw/, chunks/, embeddings/, index/, images/
```

## Evaluation

Faithfulness is the average, over answer sentences, of each sentence's highest cosine similarity to any context sentence. A score below 0.45 raises the hallucination flag. This is a similarity-based estimate, not a guarantee of factual correctness.

## Limitations

- English only
- One PDF per session
- The faithfulness evaluator uses the same embedding model as the retriever
- BLIP captions can be imprecise
- Requires an internet connection for the Groq API

## Future Work

- DOCX, TXT, Markdown and HTML support
- Multi-document querying
- Cross-encoder reranking
- Multilingual support and voice input
- User authentication
- Deployment to Streamlit Community Cloud or Hugging Face Spaces

## Author

**Sakshi Jha** (Roll No. 2215001553)
B.Tech, Computer Science and Engineering, GLA University, Mathura

**Guide:** Mr. Pradeep Kumar Pandey, Web and AI Project Lead, Hestabit Technologies Pvt. Ltd.

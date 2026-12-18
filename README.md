# Invest Telangana Global Summit 2026 — Hybrid RAG Assistant

A modular, Gemini-only Retrieval-Augmented Generation application. It uses fixed parent-child chunking, LangChain FAISS dense retrieval, LangChain BM25 sparse retrieval, Reciprocal Rank Fusion (RRF), and a Streamlit interface with in-app ingestion.

## Assignment requirements

1. **Data ingestion with fixed chunking:** PyPDFLoader → fixed parent chunks → fixed child chunks → Gemini embeddings → persistent FAISS index.
2. **Hybrid query retrieval:** dense FAISS + sparse BM25 → RRF fusion → deduplicated parent context.
3. **Basic Streamlit application:** upload and ingest PDFs in the UI, ask questions, view answers and source excerpts.

## Architecture

```text
Official summit PDF
    │
    ▼
LangChain PyPDFLoader
    │
    ▼
RecursiveCharacterTextSplitter
    │
    ├── Parent chunks (1800 chars, overlap 150)
    │       └── Stored as context for answer generation
    │
    └── Child chunks (450 chars, overlap 75)
            │
            ├── Gemini embeddings → LangChain FAISS (dense retrieval)
            └── LangChain BM25Retriever (sparse retrieval)
                         │
                         ▼
                Reciprocal Rank Fusion
                         │
                         ▼
             Group by parent_id / deduplicate
                         │
                         ▼
              Relevant parent context
                         │
                         ▼
        ChatGoogleGenerativeAI (Gemini)
                         │
                         ▼
              Grounded answer + citations
```

## Technology stack

- Python 3.10+
- Streamlit
- LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`)
- `langchain-google-genai` for Gemini chat and embeddings
- FAISS for vector similarity search
- BM25Retriever for lexical search
- PyPDFLoader for PDF loading
- JSON persistence for documents and native FAISS binary persistence (no pickle docstore loading)

## Run locally

```bash
# Create environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# Install
python -m pip install --upgrade pip
pip install -r requirements.txt

# Configure Gemini only
cp .env.example .env
# Add your Gemini key to GEMINI_API_KEY in .env

# Launch app
streamlit run app.py
```

If the repository includes the prebuilt `data/index/` artifacts, the app loads them automatically after you configure `GEMINI_API_KEY`. If the index is absent or you want to rebuild it, upload `Invest Telangana Global Summit 2026 Report.pdf` in the sidebar and click **Ingest PDF(s)**. There is no separate ingestion command.

Get a Gemini API key from https://aistudio.google.com/apikey.

## Fixed chunking configuration

Default settings are deliberately fixed for repeatable evaluation:

| Chunk type |             Size | Overlap | Purpose                                    |
| ---------- | ---------------: | ------: | ------------------------------------------ |
| Parent     | 1,800 characters |     150 | Larger context sent to Gemini              |
| Child      |   450 characters |      75 | Small retrieval units embedded and indexed |

The values are configurable through `.env` but are not adjustable in the UI. If changed after ingestion, re-ingest all documents.

## Hybrid retrieval

- **Dense:** `FAISS.similarity_search()` uses Gemini query embeddings to retrieve semantically similar child chunks.
- **Sparse:** `BM25Retriever.invoke()` finds exact keywords, names, acronyms and numbers.
- **Fusion:** Reciprocal Rank Fusion combines the two rankings using `1 / (rrf_k + rank)`.
- **Parent expansion:** matched children are grouped by `parent_id`; duplicate parents are removed and the parent text is sent to Gemini.

## Security and reliability

- Gemini key is read from `.env`; `.env` is excluded from Git.
- Do not hardcode or commit API keys.
- API credentials are read from `.env`; `.env` and Streamlit secrets are excluded from Git.
- Uploads are limited to 20 MB and 500 pages; PDF extension, signature, encryption state, parseability and extractable text are checked.
- User questions are limited to 2,000 characters. Retrieved passages and conversation history are explicitly treated as untrusted data in the generation prompt; prompt wording is a defense-in-depth measure, not a complete prompt-injection guarantee.
- FAISS is persisted as a native index plus JSON metadata. The app does not load LangChain's pickle-based FAISS docstore.
- The index manifest stores SHA-256 checksums for the FAISS and JSON artifacts; the loader checks artifact integrity and row counts before use.
- Index files are staged and the manifest is published last as a commit marker. A failed/incomplete build is rejected and can be rebuilt from the PDF.
- Temporary ingestion copies are deleted after processing. The original uploaded PDF is retained in `data/uploads/` for reproducibility.
- Detailed exceptions are logged server-side; user-facing errors avoid displaying raw provider exceptions or secrets.
- Gemini transient rate limits may still occur; check AI Studio quota and retry after the indicated wait.

## Project structure

```text
invest_telangan_hybrid_gemini/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── rag/
│   ├── config.py
│   ├── models.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── index_store.py
│   ├── ingestion.py
│   ├── retrieval.py
│   └── answer.py
└── data/
    ├── uploads/
    │   └── Invest Telangana Global Summit 2026 Report.pdf
    └── index/                 # generated on first ingestion
```

## Configuration reference

| Variable | Default | Purpose |
|---|---:|---|
| `GEMINI_API_KEY` | required | Gemini API credential; never commit the real value |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | Answer-generation model |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Embedding model used for documents and queries |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | `1800` / `150` | Parent context chunking |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | `450` / `75` | Retrieval chunking |
| `RETRIEVAL_TOP_K` | `4` | Number of parent contexts returned |
| `DENSE_FETCH_K` / `BM25_FETCH_K` | `20` / `20` | Candidate counts from each retriever |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `DATA_DIR` | `./data` | Optional persistent data directory |

## Tests

Run offline regression tests (no Gemini API call required):

```bash
python -m unittest discover -s tests -v
```

The suite covers parent-child chunk metadata, invalid PDF rejection, RRF ranking/deduplication, and prompt hardening. A live end-to-end test still requires a valid Gemini API key and should be run separately.

## Example evaluation questions

1. What were the total investment commitments announced at the summit?
2. Which sectors received the largest investment commitments?
3. Explain the CURE, PURE and RARE growth zones.
4. How many projects entered the immediate groundbreaking phase?
5. What is the Telangana–Texas Startup Corridor?
6. What employment range does the report project, and why should it be treated as a range?
7. What is the next edition date?

## Evaluation criteria mapping

| Criterion                   | How this project addresses it                                                                                                                             |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task completeness           | PDF ingestion, fixed parent-child chunking, Gemini embeddings, persistent FAISS, BM25, RRF, parent expansion, Gemini answer generation and Streamlit UI   |
| Secure coding               | Environment secrets, `.gitignore`, filename/path handling, PDF and query validation, no pickle deserialization                                            |
| Code modularity             | Separate config, loading, chunking, storage, ingestion, retrieval, models and answer modules                                                              |
| Error handling              | File validation, missing-index checks, empty extraction handling, guarded UI operations and server-side logging                                           |
| Correct LangChain API usage | `PyPDFLoader`, `RecursiveCharacterTextSplitter`, `GoogleGenerativeAIEmbeddings`, `FAISS`, `BM25Retriever`, `ChatPromptTemplate`, `ChatGoogleGenerativeAI` |

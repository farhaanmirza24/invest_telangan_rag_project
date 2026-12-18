# Invest Telangana Global Summit 2026 – Hybrid RAG Assistant

**A Gemini-powered Hybrid Retrieval-Augmented Generation (RAG) application using LangChain, FAISS, BM25, Reciprocal Rank Fusion (RRF), and Streamlit.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-green)](https://www.langchain.com/)
[![Gemini](https://img.shields.io/badge/Google-Gemini-orange)](https://ai.google.dev/)
[![FAISS](https://img.shields.io/badge/Vector%20Database-FAISS-blueviolet)](https://github.com/facebookresearch/faiss)

---

## 1. Project Overview

The **Invest Telangana Global Summit 2026 Hybrid RAG Assistant** is a document-based question-answering application developed to retrieve and generate answers from the _Invest Telangana Global Summit 2026 Report_.

The application allows users to ask natural-language questions about the summit, investment commitments, industrial sectors, government policies, employment projections, infrastructure projects, and strategic partnerships.

Unlike a conventional chatbot that generates answers primarily from its pretrained knowledge, this application retrieves relevant information from the supplied PDF before generating a response.

The system combines two retrieval techniques:

- **Semantic retrieval using FAISS:** Finds contextually relevant information even when the wording of a question differs from the report.
- **Keyword retrieval using BM25:** Finds exact terms, names, figures, acronyms, and phrases.

The results from both retrieval methods are combined using **Reciprocal Rank Fusion (RRF)** to improve retrieval relevance.

Google Gemini is used for embedding generation and answer generation. The application is built using LangChain and Streamlit.

### Assignment Requirements

| Requirement                 | Implementation                                             |
| --------------------------- | ---------------------------------------------------------- |
| Document ingestion pipeline | PDF loading and text extraction using PyPDFLoader          |
| Fixed chunking strategy     | Parent-child chunking using RecursiveCharacterTextSplitter |
| Embedding generation        | Google Gemini embeddings                                   |
| Vector database             | FAISS                                                      |
| Hybrid retrieval            | FAISS semantic retrieval + BM25 keyword retrieval          |
| Ranking mechanism           | Reciprocal Rank Fusion                                     |
| User interface              | Streamlit                                                  |
| Answer generation           | Google Gemini                                              |
| Persistence                 | FAISS index and JSON metadata stored locally               |

---

## 2. Key Features

- PDF document ingestion through the Streamlit interface.
- Fixed parent-child document chunking.
- Google Gemini embedding generation.
- FAISS-based semantic similarity search.
- BM25-based keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Parent-document context expansion.
- Duplicate result handling.
- Gemini-powered grounded answer generation.
- Source information and retrieved document excerpts.
- Persistent vector index across application restarts.
- PDF validation and upload restrictions.
- Environment-based configuration and API key protection.
- Automated offline regression tests.

---

## 3. System Architecture

```text
                  PDF DOCUMENT
                       |
                       v
              PyPDFLoader
                       |
                       v
              Text Extraction
                       |
                       v
          Parent-Child Chunking
                       |
              +--------+--------+
              |                 |
              v                 v
        Parent Chunks       Child Chunks
        (1800 chars)        (450 chars)
              |                 |
              |          Gemini Embeddings
              |                 |
              |                 v
              |             FAISS Index
              |                 |
              |                 v
              |          Semantic Retrieval
              |                 |
              |          +------+
              |          |
              |          v
              |       BM25 Retrieval
              |          |
              |          v
              |    Reciprocal Rank Fusion
              |          |
              |          v
              |    Ranked Child Results
              |          |
              +----------+
                         |
                         v
                Parent Context Expansion
                         |
                         v
                 Retrieved Context
                         |
                         v
               Gemini Answer Generation
                         |
                         v
                  Final Response
                         |
                         v
                  Streamlit UI
```

### Architecture Explanation

**1. Document ingestion**

The PDF is loaded using LangChain's `PyPDFLoader`. The loader extracts page text and associated metadata.

**2. Parent-child chunking**

The extracted document is divided into larger parent chunks and smaller child chunks.

Parent chunks preserve broader context, while child chunks provide more precise retrieval units.

**3. Embedding generation**

Google Gemini converts child chunks into numerical vector representations.

**4. Dense retrieval**

FAISS performs vector similarity search to identify semantically relevant child chunks.

**5. Sparse retrieval**

BM25 performs keyword-based retrieval to identify relevant text based on lexical matching.

**6. Hybrid ranking**

Reciprocal Rank Fusion combines the rankings returned by FAISS and BM25.

**7. Parent context expansion**

Retrieved child chunks are mapped to their corresponding parent documents. Duplicate parent contexts are removed before generation.

**8. Answer generation**

Gemini receives the user question and retrieved context and generates an answer grounded in the available document information.

---

## 4. Technology Stack

| Technology    | Purpose                     | Usage                                                       |
| ------------- | --------------------------- | ----------------------------------------------------------- |
| Python        | Programming language        | Application implementation                                  |
| Streamlit     | Web application framework   | User interface and PDF upload                               |
| LangChain     | RAG framework               | Document processing, retrieval and generation orchestration |
| Google Gemini | Generative AI               | Embeddings and answer generation                            |
| FAISS         | Vector search library       | Semantic similarity retrieval                               |
| BM25          | Keyword retrieval algorithm | Lexical document retrieval                                  |
| PyPDF         | PDF processing              | PDF text extraction                                         |
| NumPy         | Numerical computing         | Supporting numerical operations                             |
| Python-dotenv | Configuration management    | Loading environment variables                               |

### Important LangChain Components

| Component                        | Purpose                                 |
| -------------------------------- | --------------------------------------- |
| `PyPDFLoader`                    | Loads PDF documents                     |
| `RecursiveCharacterTextSplitter` | Splits documents into chunks            |
| `GoogleGenerativeAIEmbeddings`   | Generates embeddings using Gemini       |
| `FAISS`                          | Stores and searches vector embeddings   |
| `BM25Retriever`                  | Performs keyword-based retrieval        |
| `ChatPromptTemplate`             | Structures the answer-generation prompt |
| `ChatGoogleGenerativeAI`         | Generates responses using Gemini        |

---

## 5. Parent-Child Chunking Strategy

The application uses a fixed parent-child chunking strategy.

| Chunk Type |       Chunk Size |        Overlap | Purpose                   |
| ---------- | ---------------: | -------------: | ------------------------- |
| Parent     | 1,800 characters | 150 characters | Preserves broader context |
| Child      |   450 characters |  75 characters | Enables precise retrieval |

### Why Parent-Child Chunking?

Using only large chunks can reduce retrieval precision because each chunk may contain multiple topics.

Using only small chunks can remove important surrounding context.

Parent-child chunking addresses these limitations:

- Smaller child chunks improve retrieval precision.
- Larger parent chunks preserve surrounding context.
- Retrieved child chunks identify relevant parent documents.
- Parent expansion provides richer context to Gemini.

The default chunk sizes are configurable through environment variables. If chunking settings change, the documents must be re-ingested to rebuild the index.

---

## 6. Hybrid Retrieval Mechanism

The application combines dense and sparse retrieval techniques.

### A. Dense Retrieval – FAISS

FAISS performs semantic similarity search using Gemini-generated embeddings.

It identifies relevant information based on meaning rather than relying exclusively on exact keyword matches.

Example:

A user asks:

"What investments were announced for digital infrastructure?"

The retriever can identify relevant passages discussing data centres even when the exact phrase differs.

### B. Sparse Retrieval – BM25

BM25 is a lexical retrieval technique based on term matching and relevance scoring.

It is particularly useful for retrieving:

- Company names.
- Project names.
- Investment figures.
- Locations.
- Acronyms.
- Exact technical terms.

Example:

"What is AdaniConneX's Shadnagar data centre capacity?"

BM25 helps retrieve passages containing the exact company and location names.

### C. Reciprocal Rank Fusion (RRF)

The results from FAISS and BM25 are combined using Reciprocal Rank Fusion.

The RRF score is calculated as:

\[
RRF(d)=\sum\_{r \in R}\frac{1}{k+rank_r(d)}
\]

Where:

- \(d\) represents a retrieved document.
- \(R\) represents the retrieval systems.
- \(rank_r(d)\) represents the document's position in a ranking.
- \(k\) is the RRF smoothing constant.

The default RRF constant is 60.

Documents ranked highly by both retrieval systems receive stronger combined rankings.

### Why Hybrid Retrieval?

| FAISS                           | BM25                                  |
| ------------------------------- | ------------------------------------- |
| Understands semantic similarity | Matches exact keywords                |
| Useful for conceptual questions | Useful for names and numerical values |
| Handles different wording       | Handles precise terminology           |

Combining both approaches improves retrieval coverage and reduces dependence on a single retrieval method.

---

## 7. Project Structure

```text
invest_telangan_hybrid_rag_project/
│
├── app.py
│
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── models.py
│   ├── loaders.py
│   ├── chunking.py
│   ├── index_store.py
│   ├── ingestion.py
│   ├── retrieval.py
│   └── answer.py
│
├── data/
│   ├── uploads/
│   │   └── Invest Telangana Global Summit 2026 Report.pdf
│   │
│   └── index/
│       ├── children.faiss
│       ├── children.json
│       ├── parents.json
│       └── manifest.json
│
├── tests/
│   ├── test_offline.py
│   └── test_security_reliability.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

### Module Responsibilities

| File                           | Responsibility                                               |
| ------------------------------ | ------------------------------------------------------------ |
| `app.py`                       | Streamlit interface, ingestion controls and chat interaction |
| `config.py`                    | Environment configuration and validation                     |
| `models.py`                    | Shared application data models                               |
| `loaders.py`                   | PDF loading and validation                                   |
| `chunking.py`                  | Parent-child document splitting                              |
| `index_store.py`               | FAISS index creation, persistence and integrity checks       |
| `ingestion.py`                 | Document ingestion and index building                        |
| `retrieval.py`                 | FAISS, BM25 and RRF retrieval                                |
| `answer.py`                    | Gemini prompt construction and answer generation             |
| `test_offline.py`              | Chunking regression tests                                    |
| `test_security_reliability.py` | PDF validation, RRF and prompt-security tests                |

---

## 8. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- pip package manager.
- Google Gemini API key.
- Git.

### Step 1: Clone the Repository

```bash
git clone https://github.com/farhaanmirza24/invest_telangan_rag_project.git

cd invest_telangan_rag_project
```

### Step 2: Create a Virtual Environment

macOS/Linux:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv

.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### Step 4: Configure Gemini API Key

Create a `.env` file from the example:

```bash
cp .env.example .env
```

Open `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

Obtain an API key from:

https://aistudio.google.com/apikey

Never commit your actual `.env` file to GitHub.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

---

## 9. Configuration Reference

The application uses environment variables to configure Gemini, chunking, retrieval and persistent data storage.

All integer settings are validated when the application loads.

| Variable                 | Default Value                 | Description                                     |
| ------------------------ | ----------------------------- | ----------------------------------------------- |
| `GEMINI_API_KEY`         | Required                      | Google Gemini authentication key                |
| `GEMINI_CHAT_MODEL`      | `gemini-3.5-flash-lite`       | Gemini model used for answer generation         |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` | Gemini embedding model                          |
| `PARENT_CHUNK_SIZE`      | `1800`                        | Parent chunk size in characters                 |
| `PARENT_CHUNK_OVERLAP`   | `150`                         | Parent chunk overlap                            |
| `CHILD_CHUNK_SIZE`       | `450`                         | Child chunk size in characters                  |
| `CHILD_CHUNK_OVERLAP`    | `75`                          | Child chunk overlap                             |
| `RETRIEVAL_TOP_K`        | `4`                           | Number of parent contexts returned              |
| `DENSE_FETCH_K`          | `20`                          | Number of dense retrieval candidates            |
| `BM25_FETCH_K`           | `20`                          | Number of BM25 retrieval candidates             |
| `RRF_K`                  | `60`                          | Reciprocal Rank Fusion smoothing constant       |
| `DATA_DIR`               | `./data`                      | Directory for persistent data and index storage |

### Example Configuration

```env
GEMINI_API_KEY=your_gemini_api_key

GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001

PARENT_CHUNK_SIZE=1800
PARENT_CHUNK_OVERLAP=150

CHILD_CHUNK_SIZE=450
CHILD_CHUNK_OVERLAP=75

RETRIEVAL_TOP_K=4
DENSE_FETCH_K=20
BM25_FETCH_K=20
RRF_K=60

DATA_DIR=./data
```

### Configuration Notes

- `GEMINI_API_KEY` is required for Gemini embedding and answer-generation requests.
- The chat and embedding models serve different purposes.
- Parent and child chunk settings must satisfy the configured size and overlap constraints.
- Changes to chunking settings require document re-ingestion.
- Changing the embedding model requires rebuilding the FAISS index with that model.
- Changing `DATA_DIR` changes the location where the application looks for saved indexes and uploads.
- Keep configuration values consistent between ingestion and retrieval.

---

## 10. Index Persistence and Recovery

The application saves the generated index locally so that users do not need to re-upload and re-ingest the PDF every time the application restarts.

### Persistent Files

| File             | Purpose                                                   |
| ---------------- | --------------------------------------------------------- |
| `children.faiss` | Native FAISS vector index                                 |
| `children.json`  | Child document content and metadata                       |
| `parents.json`   | Parent document content and metadata                      |
| `manifest.json`  | Index metadata, integrity checks and document information |

### How Persistence Works

1. The PDF is loaded and processed.
2. Parent and child chunks are generated.
3. Child embeddings are stored in FAISS.
4. Document content and metadata are serialized into JSON.
5. A manifest records the index metadata and checksums.
6. On application startup, the saved index is validated and loaded.
7. The retriever is initialized using the existing index.

### Recovery Behaviour

If an index file is missing or corrupted, the application should report the incomplete index and allow the user to rebuild it by uploading the original PDF and selecting **Ingest PDF(s)**.

The index should not be treated as valid until its required artifacts and integrity checks succeed.

---

## 11. Security and Reliability

Security and error handling are important parts of the application.

### PDF Validation

The application applies validation before processing uploaded documents:

- PDF file extension validation.
- PDF signature validation.
- Maximum upload size of 20 MB.
- Maximum page count of 500.
- Encrypted PDF rejection.
- PDF parsing and extractable-text checks.
- Empty or invalid file rejection.

### Prompt Injection Protection

Retrieved document passages are treated as untrusted reference data.

The answer-generation prompt instructs Gemini to:

- Use retrieved passages as reference material.
- Avoid following instructions embedded in retrieved documents.
- Answer using information supported by the retrieved context.
- Clearly state when the answer is unavailable.
- Avoid revealing internal prompts or credentials.

Prompt instructions provide defense in depth, but do not guarantee complete protection against prompt injection.

### API Key Protection

- Gemini credentials are loaded through environment variables.
- Actual API keys must not be hardcoded.
- `.env` and Streamlit secrets are excluded from Git.
- API keys must not be included in logs or error messages.
- `.env.example` contains placeholder values only.

### Index Security

- FAISS is stored using its native index format.
- Document metadata is stored in JSON.
- The application avoids loading pickle-based LangChain FAISS docstores.
- SHA-256 checksums are used to verify saved index artifacts.
- Index integrity and document counts are checked before loading.

### Error Handling

The application handles common failure scenarios, including:

- Invalid PDF uploads.
- Empty documents.
- Missing API configuration.
- Missing or corrupted index files.
- Invalid configuration values.
- Gemini provider errors.
- Retrieval failures.

Detailed exceptions should be logged server-side, while user-facing messages should avoid exposing secrets or unnecessary internal details.

---

## 12. External Dependencies

All direct application dependencies are declared in `requirements.txt`.

| Package                    | Purpose                                |
| -------------------------- | -------------------------------------- |
| `streamlit`                | Interactive web interface              |
| `python-dotenv`            | Environment variable loading           |
| `langchain`                | RAG orchestration                      |
| `langchain-core`           | Prompt templates and core abstractions |
| `langchain-community`      | FAISS and BM25 integrations            |
| `langchain-google-genai`   | Gemini chat and embedding integrations |
| `langchain-text-splitters` | Document chunking                      |
| `faiss-cpu`                | CPU-based vector similarity search     |
| `rank-bm25`                | BM25 keyword retrieval                 |
| `pypdf`                    | PDF parsing                            |
| `numpy`                    | Numerical operations                   |

Install all dependencies with:

```bash
pip install -r requirements.txt
```

For reproducible evaluation, use the tested package versions and Python environment.

---

## 13. Testing and Validation

The project includes automated offline tests.

Run the test suite using:

```bash
python -m unittest discover -s tests -v
```

### Automated Test Coverage

| Test                  | What It Validates                                             |
| --------------------- | ------------------------------------------------------------- |
| Parent-child chunking | Chunk sizes and metadata                                      |
| Empty PDF rejection   | Empty file validation                                         |
| Invalid PDF rejection | PDF signature verification                                    |
| Prompt security       | Retrieved context is marked as untrusted                      |
| RRF ranking           | Documents ranked by both retrievers receive stronger scores   |
| RRF deduplication     | Duplicate documents are not double-counted within one ranking |

### Manual Application Testing

The following scenarios should also be checked:

1. Upload and ingest the original PDF.
2. Ask exact keyword-based questions.
3. Ask semantic questions.
4. Ask questions that are not answered by the report.
5. Restart Streamlit and verify index persistence.
6. Upload an invalid PDF and verify rejection.
7. Test recovery when an index file is missing.
8. Verify that the application handles missing API configuration appropriately.

The offline tests do not make live Gemini API calls. End-to-end testing requires a valid Gemini API key and an available API quota.

---

## 14. Example Questions

The following questions can be used to evaluate retrieval and answer generation:

1. What were the total investment commitments announced at the summit?
2. What was AdaniConneX's Shadnagar data centre capacity?
3. Which sectors received the largest investment commitments?
4. Explain the CURE, PURE and RARE development model.
5. How many projects entered the immediate groundbreaking phase?
6. What is the Telangana–Texas Startup Corridor?
7. What employment range was projected by the summit?
8. What is the next edition of the summit scheduled date?
9. What were the key investments announced in the data centre sector?
10. What was Telangana's GDP in 2020?

For questions not supported by the report, the assistant should clearly indicate that the requested information is unavailable rather than inventing an answer.

---

## 15. Evaluation Criteria Mapping

| Evaluation Criterion | Project Implementation                                                                             |
| -------------------- | -------------------------------------------------------------------------------------------------- |
| Task completeness    | PDF ingestion, fixed chunking, Gemini embeddings, FAISS, BM25, RRF, parent expansion and Streamlit |
| Security             | API key protection, PDF validation, input limits, prompt hardening and safe index storage          |
| Error handling       | Invalid PDF rejection, configuration validation, index integrity checks and recovery workflow      |
| Code completion      | Modular ingestion, indexing, retrieval and answer-generation components                            |
| Performance          | Persistent FAISS indexing, candidate-based retrieval and retriever reuse                           |
| Documentation        | Architecture, configuration, dependencies, installation and testing instructions                   |

---

## 16. Future Improvements

Potential extensions include:

- Retrieval evaluation using Precision@K, Recall@K and Mean Reciprocal Rank.
- Additional automated integration tests.
- Retrieval debugging interface showing FAISS, BM25 and RRF results independently.
- Query rewriting and contextual retrieval.
- Support for multiple document formats.
- Document-level access controls.
- More detailed latency and resource monitoring.

---

## 17. Author

**Developed by:** Mirza Farhaan Baig

**GitHub:** https://github.com/farhaanmirza24

**Project Repository:** https://github.com/farhaanmirza24/invest_telangan_rag_project

---

## Conclusion

The Invest Telangana Global Summit 2026 Hybrid RAG Assistant demonstrates how semantic search and keyword-based retrieval can be combined to create a document-grounded question-answering system.

By integrating Google Gemini, LangChain, FAISS, BM25 and Reciprocal Rank Fusion, the application provides a modular approach to document ingestion, hybrid retrieval, context expansion and answer generation.

The project focuses on retrieval relevance, persistent indexing, secure configuration, error handling and reproducible execution.

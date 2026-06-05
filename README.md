# 🪶 Lucas — AI-Powered Legal Insight Engine

> **Ask questions about legal documents and web articles. Get intelligent, context-aware answers instantly — powered by RAG.**

Lucas is a Retrieval-Augmented Generation (RAG) application built with Streamlit that lets you upload PDF documents or provide web URLs, then ask natural language questions and receive accurate, source-cited answers using a Large Language Model.

Originally built as a **University at Buffalo** academic project.

---

## 🚀 What Does Lucas Do?

| Feature | Description |
|---|---|
| 📄 **PDF Ingestion** | Upload one or more PDF files and extract their full text |
| 🔗 **URL Scraping** | Provide up to 3 web URLs; Lucas scrapes and cleans the page content |
| 🧠 **Semantic Search** | Chunks your content and indexes it using vector embeddings |
| 💬 **Q&A Chat** | Ask any question; Lucas retrieves the most relevant chunks and generates an answer |
| 📚 **Source Citations** | Every answer is accompanied by the source URLs or document references |
| ⚡ **API-Only, No GPU** | Runs entirely via HuggingFace Inference API — no local GPU or PyTorch needed |

---

## 🏗️ How It Works (Architecture)

```
User Input (PDF / URL)
        │
        ▼
 Text Extraction
 (PyPDF2 / BeautifulSoup)
        │
        ▼
 Text Chunking
 (RecursiveCharacterTextSplitter — 1000 chars, 100 overlap)
        │
        ▼
 Embedding Generation
 (HuggingFace API → sentence-transformers/all-MiniLM-L6-v2)
        │
        ▼
 Vector Store (NumpyVectorStore)
 Cosine Similarity Search — pure NumPy, no FAISS
        │
        ▼
 Query → Retrieve Top-K Chunks
        │
        ▼
 RAG Prompt → LLM (google/flan-t5-base via HuggingFace)
        │
        ▼
 Answer + Source Citations displayed in Streamlit UI
```

---

## 🛠️ Tech Stack

### Core Framework
| Tool | Role |
|---|---|
| [**Streamlit**](https://streamlit.io/) | Web UI framework — sidebar controls, chat input, answer rendering |
| **Python 3.x** | Primary programming language |

### AI / LLM Layer
| Tool | Role |
|---|---|
| [**LangChain**](https://www.langchain.com/) (`langchain-core`) | RAG pipeline orchestration — `PromptTemplate`, `RunnablePassthrough`, `StrOutputParser` |
| [**LangChain HuggingFace**](https://python.langchain.com/docs/integrations/llms/huggingface_endpoint) (`langchain-huggingface`) | `HuggingFaceEndpoint` wrapper to call HF-hosted LLMs |
| [**HuggingFace Hub**](https://huggingface.co/) (`huggingface-hub`) | `InferenceClient` used for embedding API calls |
| **google/flan-t5-base** | The LLM used for answer generation (served via HuggingFace Inference API) |
| **sentence-transformers/all-MiniLM-L6-v2** | Embedding model for semantic vector search (called via HF API) |

### Vector Search (Custom)
| Tool | Role |
|---|---|
| [**NumPy**](https://numpy.org/) | Powers the custom `NumpyVectorStore` — cosine similarity computed with matrix math |
| **Custom `NumpyVectorStore`** | Lightweight vector store built from scratch — stores embeddings, performs top-K similarity search |
| **Custom `NumpyRetriever`** | LangChain-compatible retriever wrapping `NumpyVectorStore`, supports LCEL pipe (`\|`) operator |

### Document Ingestion
| Tool | Role |
|---|---|
| [**PyPDF2**](https://pypdf2.readthedocs.io/) | Reads and extracts text from uploaded PDF files |
| [**BeautifulSoup4**](https://www.crummy.com/software/BeautifulSoup/) (`lxml` parser) | Scrapes and cleans HTML content from web URLs |
| [**Requests**](https://requests.readthedocs.io/) | HTTP client for fetching web page content |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` for chunking documents into manageable pieces |

### Configuration & Utilities
| Tool | Role |
|---|---|
| [**python-dotenv**](https://pypi.org/project/python-dotenv/) | Loads `HUGGINGFACEHUB_API_TOKEN` from a `.env` file |
| **pickle** | Serializes and caches the vector store to disk (`thinklet_store.pkl`) |
| **io / BytesIO** | In-memory handling of uploaded PDF files |

---

## 📁 Project Structure

```
Lucas---A-leagal-assistant/
│
├── app.py                  # Main Streamlit application (entire RAG pipeline)
├── thinklet_store.pkl      # Auto-generated vector store cache (created at runtime)
├── .env                    # API token config (not committed — create your own)
└── README.md               # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Predator5537/Lucas---A-leagal-assistant.git
cd Lucas---A-leagal-assistant
```

### 2. Install Dependencies
```bash
pip install streamlit langchain-core langchain-huggingface langchain-text-splitters \
            huggingface-hub PyPDF2 beautifulsoup4 lxml requests numpy python-dotenv
```

### 3. Set Your HuggingFace API Token
Create a `.env` file in the project root:
```env
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
```
> Get your free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 4. Run the App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 💡 Usage Guide

1. **Choose Input Mode** in the sidebar — either `🔗 URLs` or `📄 PDFs`
2. **Enter URLs** (up to 3) or **upload PDF files**
3. Click **🚀 Process Sources** — Lucas scrapes, chunks, and indexes your content
4. **Type your question** in the chat box
5. Lucas retrieves the most relevant chunks and generates a precise answer with source citations

---

## 🔑 Key Design Decisions

- **No Local GPU Required** — All model inference (embeddings + LLM) is offloaded to the HuggingFace Inference API, making this deployable on any machine.
- **No FAISS / No PyTorch** — The custom `NumpyVectorStore` uses pure NumPy cosine similarity, completely eliminating heavy C-extension or GPU dependencies.
- **Disk-Cached Vector Store** — The indexed vector store is saved to `thinklet_store.pkl` so you don't have to re-process sources on every page refresh.
- **LangChain LCEL Pipeline** — The RAG chain uses LangChain Expression Language (`PromptTemplate | LLM | StrOutputParser`) for clean, composable orchestration.

---

## 🧑‍💻 Author

**Prasun M**
University at Buffalo

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
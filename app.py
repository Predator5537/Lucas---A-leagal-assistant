import os
import pickle
import requests
import numpy as np
import streamlit as st
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from io import BytesIO
from dotenv import load_dotenv
from typing import List

# LangChain — core only, no torch-dependent imports
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
# Import directly from submodule to bypass __init__.py which triggers torch import
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint
from huggingface_hub import InferenceClient

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🧠 Lucas - AI Legal Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
        background-color: #f9f9fb;
    }
    .stTextInput>div>div>input {
        border-radius: 10px; padding: 8px; border: 1px solid #d0d0d0;
    }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .answer-box {
        background-color: #edf2fc;
        border-left: 5px solid #6C63FF;
        padding: 1rem; border-radius: 8px;
        font-size: 16px; white-space: pre-wrap;
    }
    </style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
    <div style='text-align: center;'>
        <h1 style='color: #6C63FF;'>𓂃🪶 Lucas </h1>
        <h4 style='color: #444;'>Your AI-Powered Insight Engine</h4>
        <p style='font-size: 16px;'>Upload articles or links, ask questions, get intelligent answers instantly!</p>
    </div>
""", unsafe_allow_html=True)

# ── API-based Embeddings (no torch / sentence-transformers) ───────────────────
class HFAPIEmbeddings(Embeddings):
    """Calls HuggingFace Inference API for embeddings — no local torch needed."""
    def __init__(self, model_name: str, token: str):
        self.model_name = model_name
        self.client = InferenceClient(token=token)

    def _embed(self, text: str) -> List[float]:
        result = self.client.feature_extraction(text, model=self.model_name)
        arr = np.array(result)
        # Handle shape: (seq_len, hidden) → mean pool → (hidden,)
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        elif arr.ndim == 3:
            arr = arr[0].mean(axis=0)
        return arr.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


# ── Pure NumPy Vector Store (no faiss-cpu / no C extensions) ─────────────────
class NumpyVectorStore:
    """Simple cosine-similarity vector store backed by numpy arrays."""
    def __init__(self):
        self.docs: List[Document] = []
        self.matrix: np.ndarray = np.array([])

    @classmethod
    def from_documents(cls, docs: List[Document], embeddings: Embeddings) -> "NumpyVectorStore":
        store = cls()
        store.docs = docs
        vecs = embeddings.embed_documents([d.page_content for d in docs])
        store.matrix = np.array(vecs, dtype=np.float32)
        return store

    def similarity_search(self, query_vec: List[float], k: int = 4) -> List[Document]:
        q = np.array(query_vec, dtype=np.float32)
        # Cosine similarity
        norms = np.linalg.norm(self.matrix, axis=1) * np.linalg.norm(q) + 1e-10
        scores = self.matrix @ q / norms
        top_k = np.argsort(scores)[::-1][:k]
        return [self.docs[i] for i in top_k]

    def as_retriever(self, embeddings: Embeddings, k: int = 4):
        return NumpyRetriever(self, embeddings, k)


class NumpyRetriever:
    """LangChain-compatible retriever wrapping NumpyVectorStore."""
    def __init__(self, store: NumpyVectorStore, embeddings: Embeddings, k: int):
        self.store = store
        self.embeddings = embeddings
        self.k = k

    def invoke(self, query: str) -> List[Document]:
        vec = self.embeddings.embed_query(query)
        return self.store.similarity_search(vec, k=self.k)

    def __or__(self, other):
        """Support LCEL pipe operator."""
        from langchain_core.runnables import RunnableLambda
        retriever_fn = RunnableLambda(self.invoke)
        return retriever_fn | other


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("📥 Upload or Input Your Sources")
input_mode = st.sidebar.radio("Choose input method:", ["🔗 URLs", "📄 PDFs"])

urls, pdf_docs = [], []
if input_mode == "🔗 URLs":
    for i in range(3):
        url = st.sidebar.text_input(f"🔗 Enter URL {i+1}", key=f"url_{i}")
        if url.strip():
            urls.append(url.strip())
else:
    pdf_uploads = st.sidebar.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    if pdf_uploads:
        pdf_docs = list(pdf_uploads)

process_btn = st.sidebar.button("🚀 Process Sources")
store_path = "thinklet_store.pkl"

# ── LLM (API-based, no local torch) ──────────────────────────────────────────
llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-base",
    temperature=0.7,
    max_new_tokens=512,
    huggingfacehub_api_token=HF_TOKEN
)

# ── RAG Prompt ────────────────────────────────────────────────────────────────
rag_prompt = PromptTemplate.from_template("""Use the following context to answer the question concisely.

Context:
{context}

Question: {question}

Answer:""")

def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)

# ── URL Loader ────────────────────────────────────────────────────────────────
def load_urls(url_list: List[str]) -> List[Document]:
    docs = []
    for url in url_list:
        try:
            resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(resp.text, "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            docs.append(Document(page_content=text, metadata={"source": url}))
        except Exception as e:
            st.warning(f"⚠️ Could not load {url}: {e}")
    return docs

# ── Embeddings ────────────────────────────────────────────────────────────────
@st.cache_resource
def get_embeddings():
    return HFAPIEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        token=HF_TOKEN
    )

embeddings = get_embeddings()

# ── Processing ────────────────────────────────────────────────────────────────
if process_btn:
    docs = []
    with st.spinner("⏳ Processing your content, please wait..."):
        if input_mode == "🔗 URLs":
            if not urls:
                st.warning("⚠️ Please enter at least one URL.")
                st.stop()
            raw_docs = load_urls(urls)
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            docs = splitter.split_documents(raw_docs)

        elif input_mode == "📄 PDFs":
            if not pdf_docs:
                st.warning("⚠️ Please upload at least one PDF.")
                st.stop()
            texts = []
            for pdf in pdf_docs:
                reader = PdfReader(BytesIO(pdf.read()))
                text = "\n".join(p.extract_text() for p in reader.pages if p.extract_text())
                texts.append(text)
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            docs = splitter.create_documents(texts)

        with st.spinner("🔢 Generating embeddings via API..."):
            vectorstore = NumpyVectorStore.from_documents(docs, embeddings)
            with open(store_path, "wb") as f:
                pickle.dump(vectorstore, f)

    st.success("✅ Content successfully processed and indexed!")
    st.balloons()

# ── Chat Section ──────────────────────────────────────────────────────────────
st.markdown("""
    <div style='margin-top: 30px;'>
        <h3 style='color: #333;'>🤖 Ask Anything About the Content</h3>
    </div>
""", unsafe_allow_html=True)

query = st.text_input("💬 What's your question?", key="query_input")

if query:
    if not os.path.exists(store_path):
        st.error("❌ Please process sources first using the sidebar.")
    else:
        with st.spinner("🔍 Analyzing your content with LLM..."):
            with open(store_path, "rb") as f:
                vectorstore = pickle.load(f)

            retriever = vectorstore.as_retriever(embeddings, k=4)
            source_docs = retriever.invoke(query)
            context = format_docs(source_docs)

            chain = rag_prompt | llm | StrOutputParser()
            answer = chain.invoke({"context": context, "question": query})

            sources = list(dict.fromkeys(
                d.metadata.get("source", "") for d in source_docs
                if d.metadata.get("source")
            ))

        st.markdown("### ✅ Answer")
        st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)

        if sources:
            st.markdown("### 📚 Sources")
            for src in sources:
                st.markdown(f"- {src}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
    <hr style='margin-top: 2rem;'/>
    <div style='text-align: center; font-size: 14px; color: #888;'>
        Made by Prasun M | An University at Buffalo Project
    </div>
""", unsafe_allow_html=True)

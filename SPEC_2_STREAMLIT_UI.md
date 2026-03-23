# SPEC 2: Streamlit Web UI for Dave-GPT
# `app.py` — Local RAG Study Assistant

## Overview

This spec defines a Streamlit web application that:
1. Lets users drag-and-drop documents (PDF, MP3, MP4, EPUB, IPYNB, TXT, HTML) or paste URLs
2. Builds/updates the knowledge base on demand via a button click
3. Provides a chat interface to ask questions with adjustable k (context chunks)
4. Displays answers with source citations in formatted Markdown
5. Optionally runs RAGAS evaluation metrics on each Q&A pair

**All processing is local. No API keys. No cloud. CPU-compatible.**

---

## File Structure (additions to the existing project)

```
part-time gig/
├── app.py                              # <-- THIS SPEC (Streamlit entry point)
├── evaluation/
│   ├── __init__.py
│   └── ragas_eval.py                   # RAGAS evaluation wrapper
├── build_knowledge_base.py             # From SPEC_1
├── extractors/                         # From SPEC_1
├── rag/                                # From SPEC_1
├── documents/                          # User files go here
├── uploads/                            # Streamlit uploaded files (temp)
├── dave_gpt_knowledge_base.pkl         # Generated knowledge base
└── requirements.txt                    # Updated with streamlit
```

## Additional Dependencies (beyond SPEC_1)

```
# Add to requirements.txt
streamlit
ragas
datasets               # required by ragas
langchain              # required by ragas for LLM wrappers
langchain-community    # for Ollama/HuggingFace LLM wrappers
```

Install:
```bash
pip install streamlit ragas datasets langchain langchain-community
```

---

## APP.PY — FULL SPECIFICATION

### Architecture Overview

Streamlit apps re-run the entire script from top to bottom on every user interaction.
To avoid reloading the LLM and knowledge base on every click, we use `@st.cache_resource`
for expensive objects (models, FAISS index) and `st.session_state` for mutable state.

```
┌─────────────────────────────────────────────────────────┐
│  Browser (localhost:8501)                                │
│                                                         │
│  ┌─── Sidebar ──────────┐  ┌─── Main Panel ──────────┐ │
│  │ Model selector       │  │ Document Upload (≤5)     │ │
│  │ k slider             │  │ URL Input               │ │
│  │ Chunk size slider    │  │ [Build KB] button        │ │
│  │ Show sources toggle  │  │ KB status indicator      │ │
│  │ Show RAGAS toggle    │  │ ──────────────────       │ │
│  │ Chat history toggle  │  │ Chat input box           │ │
│  │                      │  │ Answer display           │ │
│  │                      │  │ Source citations          │ │
│  │                      │  │ RAGAS metrics (optional) │ │
│  │                      │  │ Chat history             │ │
│  └──────────────────────┘  └─────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### Session State Variables

These persist across Streamlit re-runs within the same browser session:

```python
# Initialized once at the top of app.py
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []        # list of {"question": str, "answer": str, "sources": list}
if 'kb_status' not in st.session_state:
    st.session_state.kb_status = None         # None, "building", "ready", "error"
if 'kb_chunk_count' not in st.session_state:
    st.session_state.kb_chunk_count = 0
```

---

### app.py — Pseudocode with Detailed Explanations

```python
# app.py
"""
Dave-GPT Streamlit UI — Local RAG Study Assistant

Run with:
    streamlit run app.py

This will open a browser tab at http://localhost:8501
"""

import streamlit as st
import os
import sys
import tempfile
import time
import torch
import numpy as np
from pathlib import Path

# ── Ensure project modules are importable ──
# This adds the project root to Python's module search path
# so that `from extractors import ...` works regardless of
# where streamlit is launched from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from extractors import get_extractor, supported_extensions
from rag.chunker import create_chunks
from rag.embedder import build_index, load_index, _get_embed_model


# ============================================================
# PAGE CONFIG — must be the first Streamlit command
# ============================================================
st.set_page_config(
    page_title="Dave-GPT Study Assistant",
    page_icon="🎓",
    layout="wide",               # use full browser width
    initial_sidebar_state="expanded"
)


# ============================================================
# CACHED MODEL LOADERS
# ============================================================
# @st.cache_resource tells Streamlit: "Run this function once, then
# cache the return value forever (until the app restarts)."
# This is CRITICAL for models — without it, the LLM would reload
# on every single button click (1-3 minutes each time).

@st.cache_resource
def load_llm():
    """
    Load the language model for answer generation.

    Strategy:
      - If CUDA GPU is available → load Mistral-7B with 4-bit quantization
      - If CPU only → load TinyLlama-1.1B (fits in ~1 GB RAM)

    Returns:
        (model, tokenizer, device_string)

    NOTE: To use Ollama instead of HuggingFace transformers,
    replace this function's body with an Ollama client setup.
    The rest of the app doesn't care — it only calls generate_answer().
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        from transformers import BitsAndBytesConfig
        model_id = "mistralai/Mistral-7B-Instruct-v0.2"
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="cuda"
        )
    else:
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True
        )

    model.eval()
    return model, tokenizer, device


@st.cache_resource
def load_embedder():
    """Load the sentence transformer for embedding queries."""
    return _get_embed_model()


# ============================================================
# CORE FUNCTIONS
# ============================================================

def save_uploaded_files(uploaded_files) -> list[str]:
    """
    Save Streamlit UploadedFile objects to the documents/ folder.

    Streamlit's file_uploader returns in-memory file objects, not
    paths on disk. We need to write them to disk so our extractors
    (which expect file paths) can read them.

    Files are saved to documents/ (not a temp dir) so they persist
    and can be re-processed if the knowledge base is rebuilt.

    Args:
        uploaded_files: List of st.UploadedFile objects (max 5)

    Returns:
        List of saved file paths
    """
    docs_dir = os.path.join(PROJECT_ROOT, "documents")
    os.makedirs(docs_dir, exist_ok=True)

    saved_paths = []
    for uf in uploaded_files:
        dest = os.path.join(docs_dir, uf.name)
        with open(dest, 'wb') as f:
            f.write(uf.getbuffer())
        saved_paths.append(dest)

    return saved_paths


def process_files(file_paths: list[str], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Extract text from files and chunk them.

    This is the "Extract → Chunk" portion of the pipeline.
    Called when the user clicks "Build Knowledge Base".

    Uses a Streamlit progress bar to show progress since
    audio/video extraction can be slow.

    Args:
        file_paths:    List of absolute paths to process
        chunk_size:    Chunk size in characters
        chunk_overlap: Overlap between chunks

    Returns:
        List of chunk dicts [{'text': ..., 'source': ..., 'chunk_index': ...}]
    """
    all_chunks = []
    progress = st.progress(0, text="Starting extraction...")

    for i, fp in enumerate(file_paths):
        fname = os.path.basename(fp)
        progress.progress(
            (i) / len(file_paths),
            text=f"Extracting: {fname} ({i+1}/{len(file_paths)})"
        )

        extractor = get_extractor(fp)
        if extractor is None:
            st.warning(f"Skipped {fname} — unsupported file type")
            continue

        try:
            text = extractor(fp)
            if not text or len(text.strip()) < 50:
                st.warning(f"Skipped {fname} — extracted text too short")
                continue

            chunks = create_chunks(text, fname, chunk_size, chunk_overlap)
            all_chunks.extend(chunks)
            st.success(f"{fname}: {len(text):,} chars → {len(chunks)} chunks")

        except Exception as e:
            st.error(f"Error processing {fname}: {e}")
            continue

    progress.progress(1.0, text="Extraction complete!")
    return all_chunks


def retrieve_context(question: str, index, chunks: list, embed_model, k: int = 5) -> tuple:
    """
    Semantic search: find the k most relevant chunks for a question.

    HOW IT WORKS:
      1. The question is encoded into a 384-dim vector by the embedding model
      2. FAISS computes the L2 distance between this vector and every chunk vector
      3. The k closest chunks are returned

    This is the "retrieval" in Retrieval-Augmented Generation.

    Args:
        question:    The user's question string
        index:       FAISS index (loaded from .pkl)
        chunks:      List of chunk dicts (loaded from .pkl)
        embed_model: SentenceTransformer model
        k:           Number of chunks to retrieve

    Returns:
        (context_text, source_list)
        - context_text: concatenated chunk texts, separated by "---"
        - source_list:  deduplicated list of source file names
    """
    # Encode the question to a vector
    query_vec = embed_model.encode([question])
    query_vec = np.array(query_vec).astype('float32')

    # Search FAISS index
    distances, indices = index.search(query_vec, k=k)

    # Gather context text and sources
    context_parts = []
    sources = []
    for idx in indices[0]:
        chunk = chunks[idx]
        # Handle both dict format (new) and string format (old notebook)
        if isinstance(chunk, dict):
            context_parts.append(chunk['text'])
            sources.append(chunk.get('source', 'unknown'))
        else:
            context_parts.append(str(chunk))
            sources.append('unknown')

    context_text = "\n---\n".join(context_parts)
    unique_sources = list(dict.fromkeys(sources))  # deduplicate, preserve order
    return context_text, unique_sources


def generate_answer(question: str, context: str, model, tokenizer, device: str) -> str:
    """
    Generate an answer using the LLM with retrieved context.

    PROMPT STRUCTURE:
    The [INST] ... [/INST] format is the instruction template used by both
    Mistral-7B-Instruct and TinyLlama-Chat. The model reads everything inside
    [INST] as the user's request and generates its response after [/INST].

    We inject the retrieved context ("NOTES") into the prompt so the model
    answers based on YOUR lecture materials, not its general training data.
    This is what makes it a RAG system instead of just a chatbot.

    Args:
        question:   The user's question
        context:    Retrieved chunk text (from retrieve_context)
        model:      The loaded LLM
        tokenizer:  The loaded tokenizer
        device:     "cuda" or "cpu"

    Returns:
        The model's answer as a string
    """
    prompt = f"""<s>[INST] <<SYS>>
You are Dave-GPT, Dr. Wanik's AI Teaching Assistant at UConn.
Your job is to help students study by explaining concepts from the lecture notes.
Rules:
- ONLY use information from the NOTES below. Do not make things up.
- Use bullet points for lists and examples.
- If the notes don't contain the answer, say "I don't have notes on that topic."
- Cite which source file the information came from.
<</SYS>>

NOTES:
{context}

QUESTION: {question} [/INST]"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=500,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = full_text.split("[/INST]")[-1].strip()
    return answer


def process_url(url: str, chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Fetch a URL and create chunks from its content.

    Uses trafilatura to:
      1. Download the web page
      2. Extract the main content (stripping nav, ads, footers)
      3. Return clean text

    Then chunks it like any other document.

    Args:
        url:           The URL to fetch
        chunk_size:    Chunk size in characters
        chunk_overlap: Overlap between chunks

    Returns:
        List of chunk dicts
    """
    from extractors.web_extractor import extract_from_url

    text = extract_from_url(url)
    if not text or len(text.strip()) < 50:
        st.warning(f"Could not extract meaningful content from {url}")
        return []

    chunks = create_chunks(text, url, chunk_size, chunk_overlap)
    return chunks


# ============================================================
# SIDEBAR — Settings & Controls
# ============================================================

st.sidebar.title("Settings")

# ── Model info ──
st.sidebar.subheader("Model")
device_info = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
model_name = "Mistral-7B-Instruct" if torch.cuda.is_available() else "TinyLlama-1.1B"
st.sidebar.info(f"**{model_name}** on {device_info}")

# ── RAG parameters ──
st.sidebar.subheader("RAG Parameters")
k_value = st.sidebar.slider(
    "Context chunks (k)",
    min_value=1,
    max_value=20,
    value=5,
    step=1,
    help="""
    How many chunks of lecture notes Dave-GPT reads before answering.
    - k=2: Quick, focused answers (may miss context)
    - k=5: Good balance (recommended)
    - k=10-20: Deep answers (slower, may include noise)
    """
)

chunk_size = st.sidebar.slider(
    "Chunk size (chars)",
    min_value=128,
    max_value=1024,
    value=512,
    step=64,
    help="""
    Size of each text chunk when building the knowledge base.
    - 256: Very focused chunks (good for short Q&A)
    - 512: Balanced (recommended)
    - 1024: Larger context per chunk (good for summaries)
    """
)

chunk_overlap = st.sidebar.slider(
    "Chunk overlap (chars)",
    min_value=0,
    max_value=200,
    value=50,
    step=10,
    help="Overlap between consecutive chunks to avoid losing context at boundaries."
)

# ── Display options ──
st.sidebar.subheader("Display")
show_sources = st.sidebar.checkbox("Show source citations", value=True)
show_context = st.sidebar.checkbox("Show retrieved context", value=False)
show_ragas = st.sidebar.checkbox("Show RAGAS evaluation", value=False)
show_history = st.sidebar.checkbox("Show chat history", value=True)

# ── Supported formats info ──
st.sidebar.subheader("Supported Formats")
st.sidebar.caption(
    "PDF, MP3, WAV, M4A, MP4, MKV, WEBM, IPYNB, TXT, MD, HTML, EPUB"
)


# ============================================================
# MAIN PAGE
# ============================================================

st.title("Dave-GPT — AI Study Assistant")
st.caption("Local RAG-powered teaching assistant. All processing stays on your machine.")

# ── Knowledge Base Status ──
KB_PATH = os.path.join(PROJECT_ROOT, "dave_gpt_knowledge_base.pkl")
kb_exists = os.path.exists(KB_PATH)

if kb_exists:
    st.success(f"Knowledge base loaded: {KB_PATH}")
else:
    st.warning("No knowledge base found. Upload documents and click 'Build Knowledge Base'.")


# ────────────────────────────────────────────────────────────
# SECTION 1: Document Upload
# ────────────────────────────────────────────────────────────
st.header("1. Upload Documents")

# ── File upload ──
# accept_multiple_files=True enables drag-and-drop of multiple files
# The `type` parameter restricts the file picker to these extensions
uploaded_files = st.file_uploader(
    "Drag and drop files here (max 5 at a time)",
    type=["pdf", "mp3", "wav", "m4a", "mp4", "mkv", "webm",
          "ipynb", "txt", "md", "html", "epub"],
    accept_multiple_files=True,
    help="Supported: PDF, audio (MP3/WAV/M4A), video (MP4/MKV/WEBM), "
         "Jupyter notebooks, text files, HTML, EPUB"
)

# Enforce 5-file limit
if uploaded_files and len(uploaded_files) > 5:
    st.error("Maximum 5 files at a time. Please remove some files.")
    uploaded_files = uploaded_files[:5]

# ── URL input ──
url_input = st.text_input(
    "Or paste a URL to extract content from:",
    placeholder="https://docs.example.com/lecture-notes",
    help="Extracts the main content from any web page."
)

# ── Show what's in documents/ ──
docs_dir = os.path.join(PROJECT_ROOT, "documents")
if os.path.isdir(docs_dir):
    existing_files = [f for f in os.listdir(docs_dir)
                      if not f.startswith('.')]
    if existing_files:
        with st.expander(f"Documents folder ({len(existing_files)} files)"):
            for f in sorted(existing_files):
                st.text(f"  {f}")


# ────────────────────────────────────────────────────────────
# SECTION 2: Build Knowledge Base
# ────────────────────────────────────────────────────────────
st.header("2. Build Knowledge Base")

col1, col2 = st.columns([1, 3])

with col1:
    build_button = st.button(
        "Build Knowledge Base",
        type="primary",
        use_container_width=True,
        help="Process all uploaded files + documents/ folder → build FAISS index"
    )

with col2:
    rebuild_note = st.empty()
    if kb_exists:
        rebuild_note.caption("Click to rebuild with new/updated documents.")


if build_button:
    # ── Step 1: Save uploaded files to documents/ ──
    file_paths = []

    if uploaded_files:
        with st.spinner("Saving uploaded files..."):
            saved = save_uploaded_files(uploaded_files)
            file_paths.extend(saved)
            st.info(f"Saved {len(saved)} uploaded files to documents/")

    # ── Step 2: Scan documents/ for all files ──
    docs_dir = os.path.join(PROJECT_ROOT, "documents")
    if os.path.isdir(docs_dir):
        from pathlib import Path as P
        supported = set(supported_extensions())
        for root, dirs, files in os.walk(docs_dir):
            for fname in files:
                fp = os.path.join(root, fname)
                if P(fname).suffix.lower() in supported and fp not in file_paths:
                    file_paths.append(fp)

    # ── Step 3: Process URL if provided ──
    url_chunks = []
    if url_input and url_input.strip():
        with st.spinner(f"Fetching URL: {url_input}"):
            url_chunks = process_url(url_input.strip(), chunk_size, chunk_overlap)
            if url_chunks:
                st.success(f"URL: {len(url_chunks)} chunks extracted")

    # ── Step 4: Validate ──
    if not file_paths and not url_chunks:
        st.error("No documents to process. Upload files or paste a URL first.")
    else:
        # ── Step 5: Extract and chunk all files ──
        all_chunks = []

        if file_paths:
            st.subheader(f"Processing {len(file_paths)} files...")
            file_chunks = process_files(file_paths, chunk_size, chunk_overlap)
            all_chunks.extend(file_chunks)

        all_chunks.extend(url_chunks)

        if not all_chunks:
            st.error("No content could be extracted. Check your files.")
        else:
            # ── Step 6: Embed and build FAISS index ──
            with st.spinner(f"Embedding {len(all_chunks):,} chunks (this may take a minute)..."):
                build_index(all_chunks, KB_PATH)

            st.success(f"Knowledge base built! {len(all_chunks):,} chunks indexed.")
            st.balloons()

            # Force Streamlit to recognize the new KB on next interaction
            # by clearing the cached index loader
            load_knowledge_base.clear()
            st.rerun()


# ────────────────────────────────────────────────────────────
# SECTION 3: Chat Interface
# ────────────────────────────────────────────────────────────
st.header("3. Ask Dave")

# ── Load models and KB (cached) ──
# These functions use @st.cache_resource so they only run once.
# On subsequent re-runs, Streamlit returns the cached objects instantly.


@st.cache_resource
def load_knowledge_base():
    """
    Load the FAISS index and chunks from the .pkl file.
    Cached so it's only loaded once per app session.
    Returns None if no knowledge base exists yet.
    """
    if not os.path.exists(KB_PATH):
        return None, None
    return load_index(KB_PATH)


chunks_data, faiss_index = load_knowledge_base()
embed_model = load_embedder()

if chunks_data is None:
    st.info("Build a knowledge base first (Section 2) before asking questions.")
else:
    st.caption(f"Knowledge base: {len(chunks_data):,} chunks indexed")

    # ── Chat input ──
    question = st.chat_input("Ask Dave a question about your lecture materials...")

    if question:
        # ── Load LLM (cached) ──
        with st.spinner("Loading model (first time only)..."):
            model, tokenizer, device = load_llm()

        # ── Retrieve context ──
        context_text, sources = retrieve_context(
            question, faiss_index, chunks_data, embed_model, k=k_value
        )

        # ── Generate answer ──
        with st.spinner("Dave is thinking..."):
            start_time = time.time()
            answer = generate_answer(question, context_text, model, tokenizer, device)
            gen_time = time.time() - start_time

        # ── Display question ──
        st.chat_message("user").write(question)

        # ── Display answer ──
        with st.chat_message("assistant"):
            st.markdown(answer)
            st.caption(f"Generated in {gen_time:.1f}s | k={k_value} | {device.upper()}")

            # Show sources
            if show_sources and sources:
                with st.expander("Sources consulted"):
                    for src in sources:
                        st.text(f"  {src}")

            # Show raw context (for debugging)
            if show_context:
                with st.expander("Retrieved context (raw chunks)"):
                    st.text(context_text[:3000])  # cap display length

            # Show RAGAS evaluation
            if show_ragas:
                with st.expander("RAGAS Evaluation"):
                    try:
                        from evaluation.ragas_eval import evaluate_single
                        with st.spinner("Running RAGAS evaluation..."):
                            scores = evaluate_single(
                                question=question,
                                answer=answer,
                                contexts=[context_text],
                            )
                        # Display as a metric row
                        cols = st.columns(len(scores))
                        for col, (metric, value) in zip(cols, scores.items()):
                            col.metric(metric, f"{value:.2f}")
                    except ImportError:
                        st.warning(
                            "RAGAS not configured. See evaluation/ragas_eval.py"
                        )
                    except Exception as e:
                        st.error(f"RAGAS error: {e}")

        # ── Save to chat history ──
        st.session_state.chat_history.append({
            'question': question,
            'answer': answer,
            'sources': sources,
            'k': k_value,
            'time': gen_time,
        })

    # ── Display chat history ──
    if show_history and st.session_state.chat_history:
        st.subheader("Chat History")
        # Show most recent first, skip the current exchange (already shown above)
        history_to_show = st.session_state.chat_history[:-1] if question else st.session_state.chat_history
        for entry in reversed(history_to_show):
            with st.expander(f"Q: {entry['question'][:80]}..."):
                st.markdown(f"**Question:** {entry['question']}")
                st.markdown(f"**Answer:** {entry['answer']}")
                st.caption(f"k={entry['k']} | {entry['time']:.1f}s")


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Dave-GPT | Built with Streamlit, FAISS, Sentence-Transformers, and "
    f"{'Mistral-7B' if torch.cuda.is_available() else 'TinyLlama-1.1B'} | "
    "All processing is 100% local"
)
```

---

## RAGAS EVALUATION MODULE

### evaluation/__init__.py

```python
# evaluation/__init__.py
# Empty — makes this a Python package
```

### evaluation/ragas_eval.py

**What RAGAS does:**
RAGAS (Retrieval-Augmented Generation Assessment) evaluates your RAG pipeline's quality.
It answers: "Is the retrieval finding the right context?" and "Is the LLM using that context correctly?"

**Key metrics:**
- **Faithfulness**: Does the answer stick to the retrieved context? (no hallucinations)
- **Answer Relevancy**: Does the answer actually address the question?
- **Context Precision**: Are the retrieved chunks relevant to the question?
- **Context Recall**: Did we retrieve ALL the chunks needed to answer?

**Important: Running RAGAS locally (no OpenAI)**
RAGAS uses an "LLM-as-judge" pattern — it needs an LLM to evaluate the answers.
By default it tries to use OpenAI's API, but we override this with a local model.

Two options:
1. **Ollama** (recommended) — install Ollama, pull a model, RAGAS talks to it via HTTP
2. **HuggingFace pipeline** — use the same TinyLlama already loaded (simpler but lower quality eval)

```python
# evaluation/ragas_eval.py
"""
RAGAS evaluation for Dave-GPT.

This module wraps RAGAS to evaluate individual Q&A pairs from the
Streamlit chat interface.

SETUP OPTIONS:

Option A — Using Ollama (RECOMMENDED for better eval quality):
    1. Install Ollama: https://ollama.com
    2. Pull a model: ollama pull llama3.2
    3. Ollama runs as a background service on http://localhost:11434
    4. Set USE_OLLAMA = True below

Option B — Using HuggingFace (no extra install, but smaller model = less reliable eval):
    1. Set USE_OLLAMA = False below
    2. Uses the sentence-transformers model for embeddings
    3. Uses a lightweight HuggingFace model for the judge LLM

Option C — Non-LLM metrics only (no judge LLM needed):
    1. Set LLM_METRICS = False below
    2. Only runs string-similarity and BLEU-based metrics
    3. Less informative but zero extra dependencies
"""

# ── Configuration ──
USE_OLLAMA = False        # Set True if you have Ollama installed
OLLAMA_MODEL = "llama3.2" # Which Ollama model to use as judge
LLM_METRICS = True        # Set False to skip LLM-based metrics entirely


def _get_evaluator_llm():
    """
    Get the LLM wrapper that RAGAS will use as its "judge".

    RAGAS needs an LLM to compute metrics like Faithfulness and
    Answer Relevancy. This function provides that LLM, either
    from Ollama or from a local HuggingFace model.
    """
    if USE_OLLAMA:
        # Ollama exposes an OpenAI-compatible API at localhost:11434
        # LangChain's ChatOllama wraps this cleanly
        from langchain_community.chat_models import ChatOllama
        return ChatOllama(model=OLLAMA_MODEL, temperature=0)
    else:
        # Use a local HuggingFace model via LangChain's HuggingFacePipeline
        # This is the same approach as the notebook but wrapped for RAGAS
        from langchain_community.llms import HuggingFacePipeline
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        import torch

        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            temperature=0.1,
        )
        return HuggingFacePipeline(pipeline=pipe)


def _get_evaluator_embeddings():
    """
    Get the embeddings model for RAGAS.
    Reuses the same all-MiniLM-L6-v2 model used for RAG retrieval.
    """
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def evaluate_single(question: str, answer: str, contexts: list[str],
                     ground_truth: str = None) -> dict:
    """
    Evaluate a single Q&A pair using RAGAS metrics.

    This is called from the Streamlit UI after each answer is generated.
    It returns a dict of metric_name → score (0.0 to 1.0).

    Args:
        question:     The user's question
        answer:       Dave-GPT's generated answer
        contexts:     List of retrieved context strings
        ground_truth: Optional ground-truth answer for comparison
                      (if not provided, context_recall is skipped)

    Returns:
        Dict like {"faithfulness": 0.85, "answer_relevancy": 0.91, ...}
    """
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
    )
    from datasets import Dataset

    # RAGAS expects a HuggingFace Dataset with specific column names
    eval_data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
    }

    # ground_truth is optional — only include if provided
    if ground_truth:
        eval_data["ground_truth"] = [ground_truth]

    dataset = Dataset.from_dict(eval_data)

    # Select metrics based on configuration
    metrics = []
    if LLM_METRICS:
        metrics.extend([faithfulness, answer_relevancy, context_precision])

    if not metrics:
        # Fallback: return empty if no metrics configured
        return {"note": "No metrics configured. Set LLM_METRICS=True or install Ollama."}

    # Run evaluation
    llm = _get_evaluator_llm() if LLM_METRICS else None
    embeddings = _get_evaluator_embeddings()

    result = evaluate(
        dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
    )

    # Convert to plain dict
    scores = {}
    for metric in metrics:
        metric_name = metric.name
        if metric_name in result:
            scores[metric_name] = round(result[metric_name], 3)

    return scores


def evaluate_batch(qa_pairs: list[dict]) -> dict:
    """
    Evaluate multiple Q&A pairs at once (e.g., from chat history).

    Args:
        qa_pairs: List of dicts with keys: question, answer, contexts

    Returns:
        Dict of aggregated metric scores (averages)

    Usage:
        pairs = [
            {"question": "What is BNN?", "answer": "...", "contexts": [...]},
            {"question": "What is FAISS?", "answer": "...", "contexts": [...]},
        ]
        scores = evaluate_batch(pairs)
        # {"faithfulness": 0.82, "answer_relevancy": 0.88}
    """
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision
    from datasets import Dataset

    eval_data = {
        "question": [p["question"] for p in qa_pairs],
        "answer": [p["answer"] for p in qa_pairs],
        "contexts": [p["contexts"] for p in qa_pairs],
    }
    dataset = Dataset.from_dict(eval_data)

    llm = _get_evaluator_llm()
    embeddings = _get_evaluator_embeddings()

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )

    return dict(result)
```

---

## HOW THE PIECES FIT TOGETHER

```
USER ACTION                    WHAT HAPPENS
─────────────────────────────────────────────────────────
1. User drags 3 files       → Streamlit stores in memory as UploadedFile objects
   (lecture.pdf,
    recording.mp3,
    notes.epub)

2. User clicks               → save_uploaded_files() writes to documents/
   "Build Knowledge Base"    → process_files() calls the correct extractor for each:
                                 lecture.pdf  → pdf_extractor.extract()   → Markdown text
                                 recording.mp3 → audio_extractor.extract() → transcribed text
                                 notes.epub   → epub_extractor.extract()  → chapter text
                              → create_chunks() splits each text into ~512-char chunks
                              → build_index() embeds all chunks, builds FAISS index
                              → Saves dave_gpt_knowledge_base.pkl

3. User types a question     → embed_model.encode(question) → 384-dim vector
   "What is epistemic        → faiss_index.search(vector, k=5) → 5 nearest chunks
    uncertainty?"             → Chunks concatenated as "NOTES" in the prompt
                              → LLM generates answer grounded in those notes
                              → Answer displayed with source citations

4. User enables RAGAS        → evaluate_single() sends Q, A, contexts to RAGAS
   (optional)                 → RAGAS uses a judge LLM to score:
                                 - Faithfulness: "Did the answer stick to the notes?"
                                 - Relevancy: "Did the answer address the question?"
                                 - Precision: "Were the retrieved chunks relevant?"
                              → Scores displayed as metrics in the UI
```

---

## HOW TO RUN

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. (Optional) Install ffmpeg for video support
winget install ffmpeg

# 3. Create the documents folder and add files
mkdir documents
# Copy your PDFs, EPUBs, MP3s, notebooks, etc. into documents/

# 4. Option A: Build knowledge base from CLI first
python build_knowledge_base.py

# 4. Option B: Or just launch the app and use the upload UI
streamlit run app.py

# The app opens at http://localhost:8501
```

---

## OPTIONAL: OLLAMA INTEGRATION (BETTER LLM ON CPU)

If you want better answer quality than TinyLlama (1.1B), install Ollama
and use a quantized Mistral-7B or Llama-3-8B:

```bash
# 1. Install Ollama (one-time)
# Download from https://ollama.com or: winget install Ollama.Ollama

# 2. Pull a model (one-time, ~4 GB download)
ollama pull mistral          # Mistral-7B-Instruct Q4
# OR
ollama pull llama3.2         # Llama-3.2-3B (smaller, faster)
# OR
ollama pull phi3             # Phi-3-mini-3.8B (great quality/size ratio)

# 3. Ollama runs as a background service automatically
# Test it: ollama run mistral "Hello, who are you?"
```

To use Ollama in app.py, replace the `load_llm()` and `generate_answer()` functions:

```python
# ── OLLAMA VERSION of load_llm() ──
@st.cache_resource
def load_llm():
    """
    Connect to Ollama's REST API instead of loading a HuggingFace model.
    Ollama serves the model as an HTTP endpoint on localhost:11434.
    """
    import requests
    # Verify Ollama is running
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json().get("models", [])]
        print(f"Ollama models available: {models}")
    except Exception:
        raise RuntimeError(
            "Ollama is not running. Start it with: ollama serve"
        )
    return "ollama", None, "cpu"  # model/tokenizer not needed


# ── OLLAMA VERSION of generate_answer() ──
def generate_answer(question, context, model, tokenizer, device):
    import requests

    prompt = f"""You are Dave-GPT, Dr. Wanik's AI Teaching Assistant at UConn.
Use ONLY the NOTES below to answer. If the notes don't cover it, say so.

NOTES:
{context}

QUESTION: {question}"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",       # or "llama3.2", "phi3", etc.
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 500,
            }
        },
        timeout=300    # 5 min max for slow CPU inference
    )

    return response.json()["response"]
```

**Why Ollama is worth it:**
- TinyLlama (1.1B) is fast but often gives shallow or repetitive answers
- Mistral-7B via Ollama uses GGUF Q4 quantization → same 4 GB RAM but WAY better answers
- Ollama handles model caching, memory management, and streaming automatically
- The REST API means you can test queries from curl, Postman, or any HTTP client
- Industry standard — this is what most AI companies use for local inference

---

## COMPLETE requirements.txt

```
# Core ML
torch
transformers
sentence-transformers
faiss-cpu

# Document extraction
pymupdf4llm
faster-whisper
pysrt
webvtt-py
nbformat
trafilatura
ebooklib
beautifulsoup4
lxml

# RAG pipeline
langchain-text-splitters

# Web UI
streamlit

# Evaluation
ragas
datasets
langchain
langchain-community

# Utilities
numpy
```

---

## TROUBLESHOOTING

| Problem | Cause | Fix |
|---|---|---|
| `streamlit: command not found` | Not installed or not on PATH | `pip install streamlit` then restart terminal |
| App crashes on startup | Model loading OOM | Close other apps; TinyLlama needs ~1 GB free RAM |
| "Knowledge base not found" | Haven't built it yet | Upload docs and click "Build Knowledge Base" |
| Audio extraction very slow | Expected on CPU | Use `"tiny"` model in audio_extractor.py, or download the Anthology audio as text transcript |
| RAGAS errors | Missing RAGAS dependencies | `pip install ragas datasets langchain langchain-community` |
| RAGAS scores seem random | Small judge LLM (TinyLlama) | Install Ollama with a 7B+ model for reliable eval scores |
| Streamlit shows old KB | Cache not cleared | Click "Build Knowledge Base" again — it calls `load_knowledge_base.clear()` |
| EPUB extraction empty | DRM-protected file | Use the HTML or PDF Anthology download instead |
| Port 8501 in use | Another Streamlit running | `streamlit run app.py --server.port 8502` |

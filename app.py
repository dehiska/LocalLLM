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
import time
import torch
import numpy as np
from pathlib import Path

# ── Ensure project modules are importable ──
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
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'kb_status' not in st.session_state:
    st.session_state.kb_status = None
if 'kb_chunk_count' not in st.session_state:
    st.session_state.kb_chunk_count = 0
if 'kb_stale' not in st.session_state:
    st.session_state.kb_stale = False  # True after a document is deleted


# ============================================================
# CACHED MODEL LOADERS
# ============================================================

@st.cache_resource
def load_llm():
    """
    Load the language model for answer generation.

    Strategy:
      - If CUDA GPU is available → load Mistral-7B with 4-bit quantization
      - If CPU only → load TinyLlama-1.1B (fits in ~1 GB RAM)

    Returns:
        (model, tokenizer, device_string)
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


# ============================================================
# CORE FUNCTIONS
# ============================================================

def save_uploaded_files(uploaded_files) -> list[str]:
    """
    Save Streamlit UploadedFile objects to the documents/ folder.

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

    Args:
        question:    The user's question string
        index:       FAISS index (loaded from .pkl)
        chunks:      List of chunk dicts (loaded from .pkl)
        embed_model: SentenceTransformer model
        k:           Number of chunks to retrieve

    Returns:
        (context_text, source_list)
    """
    query_vec = embed_model.encode([question])
    query_vec = np.array(query_vec).astype('float32')

    distances, indices = index.search(query_vec, k=k)

    context_parts = []
    sources = []
    for idx in indices[0]:
        chunk = chunks[idx]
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

if kb_exists and not st.session_state.kb_stale:
    st.success(f"Knowledge base loaded: {KB_PATH}")
elif kb_exists and st.session_state.kb_stale:
    st.warning("Knowledge base is out of date — documents were deleted. Rebuild before asking questions.")
else:
    st.warning("No knowledge base found. Upload documents and click 'Build Knowledge Base'.")


# ────────────────────────────────────────────────────────────
# SECTION 1: Document Upload
# ────────────────────────────────────────────────────────────
st.header("1. Upload Documents")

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

# ── Show and manage what's in documents/ ──
docs_dir = os.path.join(PROJECT_ROOT, "documents")
if os.path.isdir(docs_dir):
    existing_files = [f for f in os.listdir(docs_dir) if not f.startswith('.')]
    if existing_files:
        with st.expander(f"Documents folder ({len(existing_files)} files) — click to manage"):
            st.caption("Check files to delete, then click 'Delete Selected'.")
            files_to_delete = []
            for f in sorted(existing_files):
                if st.checkbox(f, key=f"del_{f}"):
                    files_to_delete.append(f)

            if files_to_delete:
                if st.button(
                    f"Delete {len(files_to_delete)} selected file(s)",
                    type="secondary",
                    key="delete_docs_btn",
                ):
                    deleted = []
                    for fname in files_to_delete:
                        fpath = os.path.join(docs_dir, fname)
                        try:
                            os.remove(fpath)
                            deleted.append(fname)
                        except Exception as e:
                            st.error(f"Could not delete {fname}: {e}")
                    if deleted:
                        st.warning(
                            f"Deleted: {', '.join(deleted)}. "
                            "The knowledge base is now out of date — "
                            "please rebuild it before asking questions."
                        )
                        st.session_state.kb_stale = True
                        st.rerun()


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
    file_paths = []

    if uploaded_files:
        with st.spinner("Saving uploaded files..."):
            saved = save_uploaded_files(uploaded_files)
            file_paths.extend(saved)
            st.info(f"Saved {len(saved)} uploaded files to documents/")

    # Scan documents/ for all files
    docs_dir = os.path.join(PROJECT_ROOT, "documents")
    if os.path.isdir(docs_dir):
        from pathlib import Path as P
        supported = set(supported_extensions())
        for root, dirs, files in os.walk(docs_dir):
            for fname in files:
                fp = os.path.join(root, fname)
                if P(fname).suffix.lower() in supported and fp not in file_paths:
                    file_paths.append(fp)

    # Process URL if provided
    url_chunks = []
    if url_input and url_input.strip():
        with st.spinner(f"Fetching URL: {url_input}"):
            url_chunks = process_url(url_input.strip(), chunk_size, chunk_overlap)
            if url_chunks:
                st.success(f"URL: {len(url_chunks)} chunks extracted")

    if not file_paths and not url_chunks:
        st.error("No documents to process. Upload files or paste a URL first.")
    else:
        all_chunks = []

        if file_paths:
            st.subheader(f"Processing {len(file_paths)} files...")
            file_chunks = process_files(file_paths, chunk_size, chunk_overlap)
            all_chunks.extend(file_chunks)

        all_chunks.extend(url_chunks)

        if not all_chunks:
            st.error("No content could be extracted. Check your files.")
        else:
            with st.spinner(f"Embedding {len(all_chunks):,} chunks (this may take a minute)..."):
                build_index(all_chunks, KB_PATH)

            st.success(f"Knowledge base built! {len(all_chunks):,} chunks indexed.")
            st.balloons()

            st.session_state.kb_stale = False
            load_knowledge_base.clear()
            st.rerun()


# ────────────────────────────────────────────────────────────
# SECTION 3: Chat Interface
# ────────────────────────────────────────────────────────────
st.header("3. Ask Dave")

chunks_data, faiss_index = load_knowledge_base()
embed_model = load_embedder()

if chunks_data is None:
    st.info("Build a knowledge base first (Section 2) before asking questions.")
elif st.session_state.kb_stale:
    st.error(
        "Documents were deleted. The knowledge base is out of date. "
        "Please rebuild it (Section 2) before asking questions."
    )
else:
    st.caption(f"Knowledge base: {len(chunks_data):,} chunks indexed")

    question = st.chat_input("Ask Dave a question about your lecture materials...")

    if question:
        with st.spinner("Loading model (first time only)..."):
            model, tokenizer, device = load_llm()

        context_text, sources = retrieve_context(
            question, faiss_index, chunks_data, embed_model, k=k_value
        )

        with st.spinner("Dave is thinking..."):
            start_time = time.time()
            answer = generate_answer(question, context_text, model, tokenizer, device)
            gen_time = time.time() - start_time

        st.chat_message("user").write(question)

        with st.chat_message("assistant"):
            st.markdown(answer)
            st.caption(f"Generated in {gen_time:.1f}s | k={k_value} | {device.upper()}")

            if show_sources and sources:
                with st.expander("Sources consulted"):
                    for src in sources:
                        st.text(f"  {src}")

            if show_context:
                with st.expander("Retrieved context (raw chunks)"):
                    st.text(context_text[:3000])

            if show_ragas:
                with st.expander("RAGAS Evaluation"):
                    try:
                        from evaluation.ragas_eval import evaluate_single, save_results
                        import pandas as pd
                        with st.spinner("Running RAGAS evaluation..."):
                            scores = evaluate_single(
                                question=question,
                                answer=answer,
                                contexts=[context_text],
                            )
                        if scores:
                            score_cols = st.columns(len(scores))
                            for sc, (metric, value) in zip(score_cols, scores.items()):
                                if isinstance(value, (int, float)):
                                    sc.metric(metric, f"{value:.2f}")
                                else:
                                    sc.info(str(value))
                            if st.button("Save to evals/", key="save_ragas"):
                                df = pd.DataFrame([{
                                    "question": question,
                                    "answer": answer[:200],
                                    **scores,
                                }])
                                path = save_results(df)
                                st.toast(f"Results saved to {path}")
                    except ImportError:
                        st.warning(
                            "RAGAS not configured. See evaluation/ragas_eval.py"
                        )
                    except Exception as e:
                        st.error(f"RAGAS error: {e}")

        st.session_state.chat_history.append({
            'question': question,
            'answer': answer,
            'sources': sources,
            'contexts': [context_text] if isinstance(context_text, str) else context_text,
            'k': k_value,
            'time': gen_time,
        })

    if show_history and st.session_state.chat_history:
        st.subheader("Chat History")
        history_to_show = st.session_state.chat_history[:-1] if question else st.session_state.chat_history
        for entry in reversed(history_to_show):
            with st.expander(f"Q: {entry['question'][:80]}..."):
                st.markdown(f"**Question:** {entry['question']}")
                st.markdown(f"**Answer:** {entry['answer']}")
                st.caption(f"k={entry['k']} | {entry['time']:.1f}s")

        if show_ragas and len(st.session_state.chat_history) > 1:
            if st.button("Evaluate all chat history with RAGAS"):
                try:
                    from evaluation.ragas_eval import evaluate_batch
                    pairs = [
                        {
                            "question": e["question"],
                            "answer": e["answer"],
                            "contexts": e.get("contexts", []),
                        }
                        for e in st.session_state.chat_history
                    ]
                    with st.spinner("Running batch RAGAS evaluation..."):
                        batch_scores = evaluate_batch(pairs)
                    st.json(batch_scores)
                except ImportError:
                    st.warning("RAGAS not configured. See evaluation/ragas_eval.py")
                except Exception as e:
                    st.error(f"Batch RAGAS error: {e}")


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "Dave-GPT | Built with Streamlit, FAISS, Sentence-Transformers, and "
    f"{'Mistral-7B' if torch.cuda.is_available() else 'TinyLlama-1.1B'} | "
    "All processing is 100% local"
)

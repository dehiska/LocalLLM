# rag/embedder.py

import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Module-level cache
_embed_model = None


def _get_embed_model():
    """
    Lazy-load the sentence transformer model.

    all-MiniLM-L6-v2 details:
      - 384-dimensional output vectors
      - 22 million parameters (tiny — runs instantly on CPU)
      - Trained on 1 billion sentence pairs
      - Max input: 256 tokens (~512 characters)
      - Speed: ~2,000 sentences/sec on CPU

    This is the same model used in the original notebook,
    so the knowledge base is compatible with both the notebook and Streamlit app.
    """
    global _embed_model
    if _embed_model is None:
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        _embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model ready.")
    return _embed_model


def build_index(chunks: list[dict], output_path: str):
    """
    Embed all chunks and build a FAISS index.

    FAISS (Facebook AI Similarity Search) creates a data structure that
    allows finding the k most similar vectors to a query vector in
    milliseconds, even with millions of vectors.

    IndexFlatL2 = brute-force L2 (Euclidean) distance search.
    For < 100k chunks this is fast enough. For larger datasets,
    you'd switch to IndexIVFFlat (approximate search, needs training).

    The output .pkl file contains:
      - 'chunks': list of dicts with 'text', 'source', 'chunk_index'
      - 'index': serialized FAISS index (binary blob)

    This format is backwards-compatible with the notebook's existing
    loader code (cell 11), which expects data['chunks'] and data['index'].

    Args:
        chunks:      List of chunk dicts from chunker.create_chunks()
        output_path: Where to save the .pkl file
    """
    model = _get_embed_model()

    # Extract just the text for embedding
    texts = [c['text'] for c in chunks]

    print(f"Embedding {len(texts):,} chunks (batch_size=64)...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype('float32')
    # Shape: (num_chunks, 384)

    print(f"Embeddings shape: {embeddings.shape}")

    # Build FAISS index
    dimension = embeddings.shape[1]  # 384
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"FAISS index built: {index.ntotal} vectors")

    # Serialize and save
    data_to_save = {
        'chunks': chunks,
        'index': faiss.serialize_index(index),
    }
    with open(output_path, 'wb') as f:
        pickle.dump(data_to_save, f, protocol=pickle.HIGHEST_PROTOCOL)

    import os
    file_size_mb = os.path.getsize(output_path) / 1e6
    print(f"Knowledge base saved: {output_path}")
    print(f"  {len(chunks):,} chunks | {dimension}-dim | {file_size_mb:.1f} MB")


def load_index(pkl_path: str) -> tuple:
    """
    Load a previously built knowledge base.

    Returns:
        (chunks_list, faiss_index)

    Usage:
        chunks, index = load_index("dave_gpt_knowledge_base.pkl")
        # Then use index.search() for retrieval
    """
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    chunks = data['chunks']
    index = faiss.deserialize_index(data['index'])
    print(f"Loaded knowledge base: {len(chunks):,} chunks, {index.ntotal} vectors")
    return chunks, index

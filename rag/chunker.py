# rag/chunker.py

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(text: str, source_name: str, chunk_size: int = 512, chunk_overlap: int = 50) -> list[dict]:
    """
    Split a document's text into overlapping chunks for RAG.

    WHY CHUNKING MATTERS:
    - Embedding models (MiniLM) have a max input of ~256 tokens (~512 chars)
    - Shorter chunks = more precise retrieval (the embedding represents a focused topic)
    - Overlap ensures we don't cut a sentence in half at a chunk boundary

    WHY RecursiveCharacterTextSplitter:
    - It tries to split on paragraph breaks first ("\n\n")
    - If a chunk is still too big, it splits on line breaks ("\n")
    - Then on sentences (". ")
    - Then on words (" ")
    - This preserves semantic coherence better than fixed-size splitting
    - In benchmarks (Feb 2026), it scored 69% accuracy vs 54% for semantic chunking

    CHUNK SIZE RATIONALE:
    - 512 chars ≈ 100-130 tokens ≈ 3-5 sentences
    - This is the sweet spot: large enough to contain a complete idea,
      small enough that the embedding captures a specific topic
    - Overlap of 50 chars (~1 sentence) prevents losing context at boundaries

    Args:
        text:        Full document text (output of an extractor)
        source_name: File name for metadata (e.g., "lecture3.pdf")
        chunk_size:  Target chunk size in characters (default 512)
        chunk_overlap: Overlap between consecutive chunks (default 50)

    Returns:
        List of dicts, each with:
          - 'text': the chunk content
          - 'source': the source file name
          - 'chunk_index': position within the document (0, 1, 2, ...)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,         # measure by characters (not tokens)
    )

    raw_chunks = splitter.split_text(text)

    # Wrap each chunk with metadata
    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk_text = chunk_text.strip()
        if len(chunk_text) < 20:
            continue  # skip tiny fragments (headers, page numbers, etc.)

        chunks.append({
            'text': chunk_text,
            'source': source_name,
            'chunk_index': i,
        })

    return chunks

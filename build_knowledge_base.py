# build_knowledge_base.py
"""
Dave-GPT Knowledge Base Builder

Usage:
    python build_knowledge_base.py                      # process documents/ folder
    python build_knowledge_base.py --input my_docs/     # custom input folder
    python build_knowledge_base.py --output brain.pkl   # custom output path
    python build_knowledge_base.py --chunk-size 256     # smaller chunks

This script:
  1. Scans the input folder for all supported file types
  2. Extracts text from each file using the appropriate extractor
  3. Chunks the text into overlapping segments
  4. Embeds all chunks and builds a FAISS index
  5. Saves to dave_gpt_knowledge_base.pkl
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Add parent directory to path so imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extractors import get_extractor, supported_extensions
from rag.chunker import create_chunks
from rag.embedder import build_index


def scan_documents(folder: str) -> list[str]:
    """
    Recursively find all supported files in the documents folder.
    Returns a sorted list of absolute file paths.
    """
    supported = set(supported_extensions())
    files = []

    for root, dirs, filenames in os.walk(folder):
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in supported:
                files.append(os.path.join(root, fname))

    files.sort()
    return files


def main():
    parser = argparse.ArgumentParser(description="Build Dave-GPT knowledge base")
    parser.add_argument(
        '--input', '-i',
        default='documents',
        help='Folder containing documents to process (default: documents/)'
    )
    parser.add_argument(
        '--output', '-o',
        default='dave_gpt_knowledge_base.pkl',
        help='Output path for the knowledge base (default: dave_gpt_knowledge_base.pkl)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int, default=512,
        help='Chunk size in characters (default: 512)'
    )
    parser.add_argument(
        '--chunk-overlap',
        type=int, default=50,
        help='Overlap between chunks in characters (default: 50)'
    )
    args = parser.parse_args()

    # Validate input folder exists
    if not os.path.isdir(args.input):
        print(f"ERROR: Input folder not found: {args.input}")
        print(f"Create it and add your documents:")
        print(f"  mkdir {args.input}")
        print(f"Supported formats: {', '.join(supported_extensions())}")
        sys.exit(1)

    # Step 1: Find all files
    files = scan_documents(args.input)
    if not files:
        print(f"No supported files found in {args.input}/")
        print(f"Supported formats: {', '.join(supported_extensions())}")
        sys.exit(1)

    print(f"Found {len(files)} files to process:")
    for f in files:
        print(f"  {os.path.basename(f)}")
    print()

    # Step 2: Extract text from each file
    all_chunks = []
    start_time = time.time()

    for i, file_path in enumerate(files, 1):
        fname = os.path.basename(file_path)
        print(f"[{i}/{len(files)}] Processing: {fname}")

        extractor = get_extractor(file_path)
        if extractor is None:
            print(f"  SKIPPED - no extractor for {Path(file_path).suffix}")
            continue

        try:
            text = extractor(file_path)
            char_count = len(text.strip()) if text else 0
            if char_count < 50:
                print(f"  WARNING - extracted only {char_count} chars (minimum is 50), skipping {fname}")
                print(f"  Tip: if this file looks large, the extractor may have failed to parse it.")
                continue

            # Step 3: Chunk the extracted text
            chunks = create_chunks(
                text,
                source_name=fname,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap
            )
            all_chunks.extend(chunks)
            print(f"  OK - {len(text):,} chars -> {len(chunks)} chunks")

        except Exception as e:
            print(f"  ERROR - {type(e).__name__}: {e}")
            continue

    print(f"\nExtraction complete: {len(all_chunks):,} total chunks from {len(files)} files")
    print(f"Time: {time.time() - start_time:.1f}s")

    if not all_chunks:
        print("ERROR: No chunks were created. Check your documents folder.")
        sys.exit(1)

    # Step 4: Embed and index
    print()
    build_index(all_chunks, args.output)
    print(f"\nTotal time: {time.time() - start_time:.1f}s")
    print("Done! The knowledge base is ready for Dave-GPT.")


if __name__ == '__main__':
    main()

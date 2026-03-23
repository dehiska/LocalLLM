# extractors/pdf_extractor.py

import pymupdf4llm
import re


def extract(file_path: str) -> str:
    """
    Extract text from a PDF file as Markdown.

    pymupdf4llm is built on top of PyMuPDF (fitz) and is specifically
    designed for LLM/RAG pipelines. It outputs GitHub-flavored Markdown
    that preserves:
      - Headings (# H1, ## H2, etc.)
      - Tables (as Markdown tables)
      - Bold/italic formatting
      - Reading order (multi-column layouts handled correctly)

    Args:
        file_path: Absolute path to a .pdf file

    Returns:
        Full document text as a Markdown string
    """
    # to_markdown() reads all pages by default
    # Returns a single string with the full document
    md_text = pymupdf4llm.to_markdown(file_path)

    # Clean up excessive whitespace that sometimes appears between sections
    md_text = re.sub(r'\n{4,}', '\n\n\n', md_text)

    return md_text

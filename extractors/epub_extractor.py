# extractors/epub_extractor.py

import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup


def extract(file_path: str) -> str:
    """
    Extract text from an EPUB file.

    EPUB files are ZIP archives containing:
      - A manifest (table of contents)
      - Multiple XHTML files (one per chapter/section)
      - Optional CSS, images, fonts

    The Anthology LMS provides lecture content as .epub downloads.
    This extractor:
      1. Opens the EPUB with ebooklib
      2. Iterates over all "document" items (the XHTML chapter files)
      3. Parses each chapter's HTML with BeautifulSoup
      4. Extracts visible text, stripping all HTML tags
      5. Concatenates all chapters with clear separators

    Args:
        file_path: Absolute path to a .epub file

    Returns:
        Full book/document text as a single string
    """
    book = epub.read_epub(file_path, options={'ignore_ncx': True})

    # get_items_of_type is more reliable than filtering get_items() for some EPUBs
    doc_items = list(book.get_items_of_type(ebooklib.ITEM_DOCUMENT))
    print(f"  Found {len(doc_items)} document items in EPUB")

    chapters = []
    for item in doc_items:
        html_content = item.get_content().decode('utf-8', errors='ignore')

        # Try html.parser first — more permissive with malformed/XHTML content.
        # lxml can silently drop body content in some Anthology EPUB structures.
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove non-content tags
        for tag in soup(['script', 'style', 'nav']):
            tag.decompose()

        text = soup.get_text(separator='\n')

        # Clean up whitespace
        lines = [line.strip() for line in text.splitlines()]
        cleaned = '\n'.join(line for line in lines if line)

        # Fallback: if html.parser gave nothing, try lxml
        if not cleaned:
            soup2 = BeautifulSoup(html_content, 'lxml')
            for tag in soup2(['script', 'style', 'nav']):
                tag.decompose()
            lines = [l.strip() for l in soup2.get_text(separator='\n').splitlines()]
            cleaned = '\n'.join(l for l in lines if l)

        if cleaned:
            chapters.append(cleaned)

    full_text = '\n\n---\n\n'.join(chapters)
    print(f"  Extracted {len(chapters)} chapters ({len(full_text):,} chars) from EPUB")
    return full_text

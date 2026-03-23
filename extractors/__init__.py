# extractors/__init__.py

from pathlib import Path
from .pdf_extractor import extract as extract_pdf
from .audio_extractor import extract as extract_audio
from .video_extractor import extract as extract_video
from .notebook_extractor import extract as extract_notebook
from .text_extractor import extract as extract_text
from .web_extractor import extract as extract_html
from .epub_extractor import extract as extract_epub

# Registry: file extension → extractor function
EXTRACTOR_REGISTRY = {
    '.pdf':   extract_pdf,
    '.mp3':   extract_audio,
    '.wav':   extract_audio,
    '.m4a':   extract_audio,
    '.mp4':   extract_video,
    '.mkv':   extract_video,
    '.webm':  extract_video,
    '.ipynb': extract_notebook,
    '.txt':   extract_text,
    '.md':    extract_text,
    '.html':  extract_html,
    '.htm':   extract_html,
    '.epub':  extract_epub,
}

def get_extractor(file_path: str):
    """
    Returns the appropriate extractor function for a file, or None if unsupported.

    Usage:
        extractor = get_extractor("lecture3.pdf")
        if extractor:
            text = extractor("lecture3.pdf")
    """
    ext = Path(file_path).suffix.lower()
    return EXTRACTOR_REGISTRY.get(ext)

def supported_extensions() -> list:
    """Returns list of supported file extensions for UI display."""
    return sorted(EXTRACTOR_REGISTRY.keys())

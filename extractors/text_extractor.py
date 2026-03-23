# extractors/text_extractor.py


def extract(file_path: str) -> str:
    """
    Read a plain text file (.txt, .md, .csv notes, etc).

    Tries UTF-8 first, falls back to latin-1 (which never fails because
    every byte is a valid latin-1 character). This handles the common case
    of files saved from Windows with non-UTF-8 encoding.

    Args:
        file_path: Absolute path to a text file

    Returns:
        File contents as a string
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except UnicodeDecodeError:
        with open(file_path, 'r', encoding='latin-1') as f:
            return f.read()

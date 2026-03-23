# extractors/web_extractor.py

import trafilatura


def extract(file_path: str) -> str:
    """
    Extract main content from an HTML file (saved web page).

    trafilatura is purpose-built for "content extraction" — it automatically
    identifies the main article/content area and strips away:
      - Navigation bars, sidebars, footers
      - Ads, cookie banners
      - Script/style tags
      - Boilerplate text

    It scores F1=0.958 on content extraction benchmarks, far above
    BeautifulSoup (0.860) for this task.

    Args:
        file_path: Absolute path to an .html file

    Returns:
        Clean extracted text
    """
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        html = f.read()

    text = trafilatura.extract(html)
    if not text:
        # Fallback: if trafilatura can't find main content,
        # return all visible text (less clean but better than nothing)
        text = trafilatura.extract(html, favor_recall=True)

    return text or ""


def extract_from_url(url: str) -> str:
    """
    Fetch a URL and extract its main content.

    This is used for the URL-input feature in the Streamlit UI.
    The fetch happens over the network, but the extraction is local.

    Args:
        url: Full URL (e.g., "https://docs.python.org/3/tutorial/")

    Returns:
        Clean extracted text from the page
    """
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise ValueError(f"Could not fetch URL: {url}")

    text = trafilatura.extract(downloaded)
    if not text:
        text = trafilatura.extract(downloaded, favor_recall=True)

    return text or ""

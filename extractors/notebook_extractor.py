# extractors/notebook_extractor.py

import nbformat


def extract(file_path: str) -> str:
    """
    Extract text from a Jupyter notebook (.ipynb).

    Jupyter notebooks are JSON files with a list of "cells". Each cell is
    either 'markdown' (explanatory text) or 'code' (Python code). Both are
    valuable for a study-assistant RAG:
      - Markdown cells contain lecture explanations, definitions, instructions
      - Code cells contain examples, implementations, and comments

    We wrap code cells in ```python fences so the chunker and LLM can
    distinguish code from prose.

    Cell outputs (print statements, plots, errors) are EXCLUDED because:
      - They're often very long (dataframe prints, training logs)
      - They duplicate what the code already says
      - They add noise to the embeddings

    Args:
        file_path: Absolute path to a .ipynb file

    Returns:
        Combined text of all cells, markdown and code interleaved
    """
    # as_version=4 is the current notebook format (v4.x)
    nb = nbformat.read(file_path, as_version=4)

    parts = []
    for i, cell in enumerate(nb.cells):
        source = cell.source.strip()
        if not source:
            continue   # skip empty cells

        if cell.cell_type == 'markdown':
            parts.append(source)
        elif cell.cell_type == 'code':
            # Wrap in fenced code block so the LLM knows it's code
            parts.append(f"```python\n{source}\n```")
        # 'raw' cells are rare and usually not useful — skip them

    # Join with double newline to create clear boundaries between cells
    full_text = "\n\n".join(parts)
    print(f"  Extracted {len(nb.cells)} cells ({len(full_text):,} chars) from notebook")
    return full_text

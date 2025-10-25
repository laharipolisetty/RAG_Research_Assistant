# utils/text_processing.py
import math

def chunk_text(text, chunk_size=800, overlap=150):
    """
    Character-based chunking with overlap.
    Returns list of chunks (strings).
    """
    if not text:
        return []
    text = text.strip()
    chunks = []
    step = chunk_size - overlap
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks

"""Split documents into overlapping word-window chunks for retrieval."""
import re


def split_words(text):
    """Whitespace-split `text`, dropping empty strings. None -> []."""
    if text is None:
        return []
    return [word for word in re.split(r"\s+", text) if word]


def chunk_text(text, size=200, overlap=40):
    """Return chunks of `size` words that overlap by `overlap` words.

    Every word lands in at least one chunk, and no chunk is a strict subset
    of the one before it.
    """
    if overlap >= size:
        raise ValueError("overlap must be less than size")
    words = split_words(text)
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):  # this window reached the last word
            break
    return chunks


def chunk_document(doc, size=200, overlap=40):
    """doc = {"id", "title", "text", "date", "source"} -> list of chunk dicts."""
    return [
        {
            "chunk_id": f"{doc['id']}#{i}",
            "doc_id": doc["id"],
            "title": doc.get("title"),
            "date": doc.get("date"),
            "source": doc.get("source"),
            "text": chunk,
        }
        for i, chunk in enumerate(chunk_text(doc.get("text"), size, overlap))
    ]

"""Split documents into overlapping word-window chunks for retrieval."""
import re


def split_words(text):
    if text is None:
        return []
    words = re.split(r"\s+", text)
    return [word for word in words if word]


def chunk_text(text, size=200, overlap=40):
    """Return a list of chunk strings, each `size` words, overlapping by `overlap`."""
    if overlap >= size:
        raise ValueError("overlap must be less than size")
    words = split_words(text)
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):   # this window reached the last word
            break
    return chunks   
    


def chunk_document(doc, size=200, overlap=40):
    """doc = {"id", "title", "text", "date", "source"} -> list of chunk dicts."""
    chunks = []
    for i, chunk in enumerate(chunk_text(doc["text"], size, overlap)):
        chunks.append(
            {
                "chunk_id": f"{doc['id']}#{i}",
                "doc_id": doc["id"],
                "title": doc.get("title"),
                "date": doc.get("date"),
                "source": doc.get("source"),
                "text": chunk,
            }
        )
    return chunks
    


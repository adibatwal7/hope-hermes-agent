"""Text embedders behind one small interface: encode_docs / encode_queries.

- SentenceTransformerEmbedder: real semantic embeddings (default model:
  sentence-transformers/all-MiniLM-L6-v2, 384-dim, runs on CPU). Needs
  `pip install sentence-transformers` and a one-time model download.
- HashingEmbedder: deterministic hashed bag-of-words vectors. It is NOT
  semantic; it exists so tests run offline and fast.

Every embedder returns L2-normalized float32 numpy arrays, so cosine
similarity is a dot product.
"""
import hashlib

from .text import tokenize

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _normalize_rows(matrix):
    import numpy as np

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


class HashingEmbedder:
    name = "hashing"

    def __init__(self, dim=512):
        self.dim = dim

    def _encode(self, texts):
        import numpy as np

        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
            for feat in features:
                digest = hashlib.md5(feat.encode()).digest()
                col = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[row, col] += sign
        return _normalize_rows(out)

    def encode_docs(self, texts):
        return self._encode(texts)

    def encode_queries(self, texts):
        return self._encode(texts)


class SentenceTransformerEmbedder:
    # Models trained with instruction prefixes do better when you use them.
    PREFIXES = {
        "intfloat/e5": ("query: ", "passage: "),
        "BAAI/bge": ("Represent this sentence for searching relevant passages: ", ""),
    }

    def __init__(self, model_name=DEFAULT_MODEL, batch_size=32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "Semantic search needs sentence-transformers: "
                "pip install -r requirements.txt (or set embedder to 'none' "
                "for keyword-only search)."
            ) from e
        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)
        self.query_prefix, self.doc_prefix = "", ""
        for family, (q, d) in self.PREFIXES.items():
            if model_name.startswith(family):
                self.query_prefix, self.doc_prefix = q, d

    def _encode(self, texts, prefix):
        vectors = self.model.encode(
            [prefix + (t or "") for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype("float32")

    def encode_docs(self, texts):
        return self._encode(texts, self.doc_prefix)

    def encode_queries(self, texts):
        return self._encode(texts, self.query_prefix)


def get_embedder(spec):
    """'none'/None -> None (keyword only); 'hashing' -> HashingEmbedder;
    anything else is a sentence-transformers model name."""
    if spec in (None, "", "none"):
        return None
    if spec == "hashing":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(spec)

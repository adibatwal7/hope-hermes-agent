"""Tokenizing and sentence splitting shared by the retrievers."""
import re

# A small English stopword list: enough to stop "the" and "of" from dominating
# BM25 on short queries, small enough to keep domain words like "signal".
STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its may might more most no not of on or our
    should so such than that the their them then there these they this those
    to was we were what when where which while who why will with would you
    your""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


_KEEP_S = ("ss", "us", "is", "ous")
# Words that end in -ed but aren't past tenses.
_NOT_PAST = frozenset("""embed speed need feed seed breed bleed proceed exceed succeed
    shed bed red wed hundred""".split())


def stem(word):
    """Light, consistent suffix stripping: 'training', 'trained' and 'trains'
    all become 'train'; 'embeddings', 'embedding' and 'embed' all become
    'embed'; 'based' and 'base' both become 'base'. Short words, -ss/-us/-is
    endings and non-past '-ed' words are left alone."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("s") and not word.endswith(_KEEP_S):
        word = word[:-1]
    if word in _NOT_PAST:
        return word
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            base = word[: -len(suffix)]
            if base[-1] == base[-2] and base[-1] not in "aeiouylsz":
                base = base[:-1]          # running -> run
            elif len(base) == 3 and base[-1] not in "aeiouy":
                base += "e"               # based -> base, tuned -> tune
            return base
    if len(word) >= 5 and word.endswith("e") and not word.endswith("ee"):
        word = word[:-1]                  # release -> releas, matching released
    return word


def tokenize(text, drop_stopwords=True, stemming=True):
    """Lowercase alphanumeric tokens, lightly stemmed. None -> []."""
    if not text:
        return []
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


def split_sentences(text):
    """Rough sentence split, good enough to pick a highlight from an abstract."""
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]

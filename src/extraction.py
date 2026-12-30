"""Select standalone sentences from a stream of Wikipedia articles."""
import random
import re
from pathlib import Path

import pandas as pd


def wikipedia_stream(seed=123):
    """Stream English Wikipedia articles from the November 2023 snapshot.

    Parameters
    ----------
    seed : int, default 123
        Random seed.

    Returns
    -------
    datasets.IterableDataset
        Articles shuffled with a buffer of 10,000 records.
    """
    from datasets import load_dataset

    dataset = load_dataset("wikimedia/wikipedia", "20231101.en",
                           split="train", streaming=True)
    return dataset.shuffle(seed=seed, buffer_size=10000)


def make_sentencizer():
    """Set up rule-based sentence segmentation for English.

    Returns
    -------
    spacy.language.Language
        English pipeline with the sentencizer component.
    """
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def extract_paragraphs(text, nlp):
    """Remove numeric citations and keep paragraphs with at least three sentences.

    Parameters
    ----------
    text : str
        Article text with newline-separated paragraphs.
    nlp : spacy.language.Language
        spaCy pipeline that detects sentence boundaries.

    Returns
    -------
    list[list[str]]
        One list of nonempty sentences per retained paragraph.
    """
    paragraphs = text.split("\n")
    result = []
    for paragraph in paragraphs:
        paragraph = re.sub(r"\[\d+\]", "", paragraph).strip()
        if not paragraph:
            continue
        doc = nlp(paragraph)
        sentences = [
            sent.text.strip()
            for sent in doc.sents
            if sent.text.strip()
        ]
        if len(sentences) >= 3:
            result.append(sentences)
    return result


def is_valid_sentence(sentence, min_words=5, max_words=50):
    """Check sentence length, final punctuation and opening words.

    Parameters
    ----------
    sentence : str
        Sentence to process.
    min_words : int, default 5
        Minimum word count, inclusive.
    max_words : int, default 50
        Maximum word count, inclusive.

    Returns
    -------
    bool
        True if the sentence meets the word limits, ends in a period and does not
        start with an excluded word such as 'he' or 'this'.
    """
    n_words = len(sentence.split())

    if not min_words <= n_words <= max_words:
        return False

    if not sentence.endswith("."):
        return False
    if re.match(
        r"^(he|she|it|they|this|these|those|his|her|their)\b",
        sentence,
        flags=re.IGNORECASE
    ):
        return False

    return True


def normalize_sentence(sentence):
    """Lowercase the sentence, trim its edges and collapse whitespace.

    Parameters
    ----------
    sentence : str
        Sentence to process.

    Returns
    -------
    str
        Normalized text for duplicate detection.
    """
    return re.sub(r"\s+", " ", sentence.strip().lower())


def collect(dataset, n, *, seed=123, nlp=None):
    """Sample at most one unique sentence per article.

    Parameters
    ----------
    dataset : Iterable[dict]
        Articles with id, title and text fields.
    n : int
        Maximum number of sentences to select.
    seed : int, default 123
        Random seed.
    nlp : spacy.language.Language | None, default None
        spaCy pipeline that detects sentence boundaries. If omitted, a new pipeline
        is created.

    Returns
    -------
    pd.DataFrame
        Up to n rows with source_id, title, premise and an empty approved field.

    Raises
    ------
    ValueError
        If n is less than one or no suitable sentences are found.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if nlp is None:
        nlp = make_sentencizer()
    rng = random.Random(seed)
    seen, ids, rows = set(), set(), []
    for article in dataset:
        key = str(article['id'])
        if key in ids:
            continue
        candidates = [s for paragraph in extract_paragraphs(article['text'], nlp)
                      for s in paragraph if is_valid_sentence(s)
                      and normalize_sentence(s) not in seen]
        if not candidates:
            continue
        s = rng.choice(candidates)
        seen.add(normalize_sentence(s))
        ids.add(key)
        rows.append(dict(source_id=key, title=article['title'], premise=s, approved=''))
        if len(rows) == n:
            break
    if not rows:
        raise ValueError("No suitable sentences")
    return pd.DataFrame(rows)


def create_review(path, n=20, seed=123):
    """Save sampled Wikipedia sentences to a new CSV for manual review.

    Parameters
    ----------
    path : str | Path
        Destination CSV for manual review.
    n : int, default 20
        Maximum number of sentences to select.
    seed : int, default 123
        Random seed.

    Returns
    -------
    pd.DataFrame
        Candidate sentences with an empty approved column.

    Raises
    ------
    FileExistsError
        If the destination file already exists.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Archive {path} before starting a new run")
    sources = collect(wikipedia_stream(seed), n, seed=seed)
    sources.to_csv(path, index=False, mode="x", encoding="utf-8-sig")
    return sources

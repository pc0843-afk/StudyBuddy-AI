import os
import json
import hashlib
import tempfile
from dotenv import load_dotenv
from google import genai

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
NOTES_DIR = "notes"
CACHE_DIR = ".cache"
CACHE_FILE = os.path.join(CACHE_DIR, "embeddings.json")

_client = None
_cache_dirty = False

os.makedirs(CACHE_DIR, exist_ok=True)


def _get_client():
    """Lazily initialize the Gemini client so importing rag never exposes or requires a key."""
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

    _client = genai.Client(api_key=api_key)
    return _client


def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


# Load saved embedding cache
embedding_cache = _load_cache()


def save_cache():
    """Persist the embedding cache atomically to avoid corruption."""
    global _cache_dirty
    os.makedirs(CACHE_DIR, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=CACHE_DIR, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(embedding_cache, file)
        os.replace(tmp_path, CACHE_FILE)
        _cache_dirty = False
    except OSError:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


# Split notes into overlapping word chunks
def chunk_text(text, size=500, overlap=50):
    words = text.split()

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Use size > overlap >= 0.")

    chunks = []
    start = 0

    while start < len(words):
        end = start + size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# Generate embeddings and cache them
def embed(text, auto_save=True):
    global _cache_dirty
    cache_key = hashlib.sha256(
        (EMBEDDING_MODEL + text).encode("utf-8")
    ).hexdigest()

    if cache_key in embedding_cache:
        return embedding_cache[cache_key]

    response = _get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    vector = list(response.embeddings[0].values)

    embedding_cache[cache_key] = vector
    _cache_dirty = True
    if auto_save:
        save_cache()

    return vector


# Calculate cosine similarity
def cosine_similarity(a, b):
    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def load_notes(notes_dir=NOTES_DIR, extra_notes=None):
    """Load .txt notes from disk and merge optional in-memory uploaded notes.

    Uploaded notes take precedence if a filename matches an existing note.
    """
    documents = {}

    if os.path.isdir(notes_dir):
        for filename in sorted(os.listdir(notes_dir)):
            if not filename.lower().endswith(".txt"):
                continue

            file_path = os.path.join(notes_dir, filename)
            if not os.path.isfile(file_path):
                continue

            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as file:
                    text = file.read()
            except OSError:
                continue

            if text.strip():
                documents[filename] = text

    if extra_notes:
        for filename, text in extra_notes.items():
            if text and text.strip():
                documents[filename] = text

    return documents


# Retrieve relevant chunks from notes
def retrieve(question, top_k=3, extra_notes=None, verbose=True):
    documents = load_notes(NOTES_DIR, extra_notes=extra_notes)

    if not documents:
        if verbose:
            print("No study notes found.")
        return []

    all_chunks = []
    for filename in sorted(documents.keys()):
        chunks = chunk_text(documents[filename])
        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": filename
            })

    if not all_chunks:
        if verbose:
            print("No study notes found.")
        return []

    if verbose:
        print(f"Total chunks found: {len(all_chunks)}")

    question_vector = embed(question, auto_save=False)
    results = []

    for chunk in all_chunks:
        chunk_vector = embed(chunk["text"], auto_save=False)

        score = cosine_similarity(
            question_vector,
            chunk_vector
        )

        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "score": score
        })

    if _cache_dirty:
        save_cache()

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]

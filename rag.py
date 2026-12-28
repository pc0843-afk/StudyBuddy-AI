
import os
import json
import hashlib
from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

client = genai.Client(api_key=API_KEY)

EMBEDDING_MODEL = "gemini-embedding-001"
NOTES_DIR = "notes"
CACHE_DIR = ".cache"
CACHE_FILE = os.path.join(CACHE_DIR, "embeddings.json")

os.makedirs(CACHE_DIR, exist_ok=True)

# Load saved embedding cache
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as file:
        embedding_cache = json.load(file)
else:
    embedding_cache = {}


def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(embedding_cache, file)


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
def embed(text):
    cache_key = hashlib.sha256(
        (EMBEDDING_MODEL + text).encode("utf-8")
    ).hexdigest()

    if cache_key in embedding_cache:
        return embedding_cache[cache_key]

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    vector = list(response.embeddings[0].values)

    embedding_cache[cache_key] = vector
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


# Retrieve relevant chunks from notes
def retrieve(question, top_k=3):
    all_chunks = []

    if not os.path.isdir(NOTES_DIR):
        print("Notes folder not found.")
        return []

    for filename in sorted(os.listdir(NOTES_DIR)):
        if not filename.endswith(".txt"):
            continue

        file_path = os.path.join(NOTES_DIR, filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        chunks = chunk_text(text)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": filename
            })

    if not all_chunks:
        print("No study notes found.")
        return []

    print(f"Total chunks found: {len(all_chunks)}")

    question_vector = embed(question)
    results = []

    for chunk in all_chunks:
        chunk_vector = embed(chunk["text"])

        score = cosine_similarity(
            question_vector,
            chunk_vector
        )

        results.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]

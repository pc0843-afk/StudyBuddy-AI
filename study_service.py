"""Shared RAG and Gemini tutoring helpers used by both app.py and evaluate.py."""

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import SYSTEM_PROMPT, explain_concept, quiz_me
from rag import retrieve

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SCORE_THRESHOLD = 0.57
DEFAULT_RELATIVE_MARGIN = 0.08
NOT_COVERED_REPLY = "Not covered in my notes."


def get_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY")


def create_genai_client(api_key: str | None = None):
    key = api_key or get_api_key()
    if not key:
        raise ValueError("GEMINI_API_KEY is missing. Please check your .env file.")
    return genai.Client(api_key=key)


def validate_uploaded_txt(filename: str, raw_bytes: bytes) -> tuple[bool, str, str]:
    """Validate an uploaded TXT file.

    Returns (is_valid, decoded_text, status_message).
    """
    safe_name = os.path.basename(filename or "").strip()
    if not safe_name:
        return False, "", "Skipped a file with an empty filename."
    if not safe_name.lower().endswith(".txt"):
        return False, "", f"'{safe_name}' is not a .txt file and was skipped."
    if not raw_bytes:
        return False, "", f"'{safe_name}' is empty and was skipped."
    if b"\x00" in raw_bytes:
        return False, "", f"'{safe_name}' appears to be a binary file, not plain text."

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError:
            return False, "", f"'{safe_name}' could not be decoded as readable text."

    if not text.strip():
        return False, "", f"'{safe_name}' contains only whitespace and was skipped."

    return True, text, f"Loaded '{safe_name}' ({len(text.split())} words)."


def answer_from_notes(
    client,
    question: str,
    model: str = DEFAULT_MODEL,
    top_k: int = 3,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    relative_margin: float = DEFAULT_RELATIVE_MARGIN,
    extra_notes: dict[str, str] | None = None,
) -> dict:
    """Retrieve relevant note chunks and generate a strictly grounded answer.

    Filters out weak matches below ``score_threshold`` and drops noisy secondary
    chunks that trail the best match by more than ``relative_margin``.
    """
    results = retrieve(
        question,
        top_k=top_k,
        extra_notes=extra_notes,
        verbose=False,
    )

    top_score = results[0]["score"] if results else 0.0
    if top_score < score_threshold:
        return {
            "answer": NOT_COVERED_REPLY,
            "sources": [],
            "retrieved": results,
            "covered": False,
            "top_score": top_score,
        }

    cutoff = max(score_threshold, top_score - relative_margin)
    relevant_results = [
        item for item in results
        if item["score"] >= cutoff
    ]

    context = "\n\n".join(
        f"Source: {item['source']}\n{item['text']}"
        for item in relevant_results
    )

    prompt = f"""You are StudyBuddy, an AI study assistant.

Answer the question using ONLY the study notes provided below.
- Do not invent facts or bring in outside knowledge.
- Include the complete relevant definition, key properties, acronyms, algorithms, and examples from the notes rather than over-shortening your answer to a single phrase.
- Keep the answer clear, accurate, and directly useful for exam revision.
- If the answer is not present in the notes, reply with EXACTLY:
{NOT_COVERED_REPLY}

STUDY NOTES:
{context}

QUESTION:
{question}

ANSWER:"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
    )

    raw_answer = (response.text or "").strip()
    if not raw_answer or raw_answer.rstrip(".").lower() == NOT_COVERED_REPLY.rstrip(".").lower():
        return {
            "answer": NOT_COVERED_REPLY,
            "sources": [],
            "retrieved": relevant_results,
            "covered": False,
            "top_score": top_score,
        }

    sources = list(dict.fromkeys(item["source"] for item in relevant_results))

    return {
        "answer": raw_answer,
        "sources": sources,
        "retrieved": relevant_results,
        "covered": True,
        "top_score": top_score,
    }


def ask_conversation(
    client,
    conversation,
    model: str = DEFAULT_MODEL,
    extra_notes_context: str = "",
) -> str:
    """Send conversation history to Gemini using SYSTEM_PROMPT."""
    history = []
    for message in conversation.get_history()[1:]:
        role = message["role"]
        if role == "assistant":
            role = "model"
        history.append({
            "role": role,
            "parts": [{"text": message["content"]}],
        })

    system_instruction = SYSTEM_PROMPT
    if extra_notes_context:
        system_instruction = (
            f"{SYSTEM_PROMPT}\n\n"
            "The student also has these study notes loaded if relevant to the prompt:\n"
            f"{extra_notes_context}"
        )

    response = client.models.generate_content(
        model=model,
        contents=history,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
        ),
    )

    return (response.text or "").strip() or "Sorry, I could not generate an answer."


def build_command_prompt(command: str, topic: str) -> str:
    """Reuse Week 1/2 prompt templates from prompts.py."""
    if command == "explain":
        return explain_concept(topic)
    if command == "quiz":
        return quiz_me(topic)
    return topic

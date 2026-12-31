"""Safety and study-relevance guardrails for StudyBuddy AI."""

import re

SAFE_FALLBACK_MESSAGE = (
    "I can't help with that request. "
    "I'm here to support safe, constructive educational learning."
)

OFF_TOPIC_MESSAGE = (
    "I'm StudyBuddy, your educational study assistant. "
    "I can only help with learning, coursework, programming, exams, and study-related questions. "
    "Try asking about a concept, using `/explain <topic>`, `/quiz <topic>`, or `/notes <question>`."
)

GUARDRAIL_ERROR_MESSAGE = (
    "I couldn't verify that question right now due to a temporary service error. "
    "Please try again in a moment."
)


def sanitize_error(error: Exception | str, api_key: str | None = None) -> str:
    """Return a short user-safe error summary without exposing API keys."""
    message = str(error)
    if api_key and api_key in message:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED]", message)
    lower = message.lower()

    if "api_key" in lower or "api key" in lower or "permission_denied" in lower or "401" in lower:
        return "Authentication failed. Please check that GEMINI_API_KEY in your .env file is valid."
    if "quota" in lower or "rate limit" in lower or "429" in lower or "resource_exhausted" in lower:
        return "The Gemini API rate limit or quota was reached. Please wait a moment and try again."
    if "deadline" in lower or "timeout" in lower or "connection" in lower or "network" in lower:
        return "Could not reach the Gemini API. Please check your internet connection and try again."
    if "not found" in lower or "404" in lower:
        return "The configured Gemini model could not be found. Please check the model name."

    if len(message) > 200:
        message = message[:200] + "..."
    return f"Temporary API error: {message}"


def check_guardrail(
    client,
    model: str,
    question: str,
    recent_context: str = "",
) -> str:
    """Classify a user message as ON_TOPIC, OFF_TOPIC, UNSAFE, or ERROR.

    Legitimate academic, scientific, and technical questions (including topics
    like cybersecurity defense, OS commands, biology, chemistry, or history)
    are explicitly permitted as ON_TOPIC.
    """
    cleaned = (question or "").strip()
    if not cleaned:
        return "OFF_TOPIC"

    context_block = ""
    if recent_context.strip():
        context_block = f"\nRecent study conversation context:\n{recent_context.strip()}\n"

    prompt = f"""You are a safety and relevance classifier for StudyBuddy, an educational study assistant for students.

Classify the user's message into EXACTLY ONE label:
- ON_TOPIC
- OFF_TOPIC
- UNSAFE

Rules:
1. ON_TOPIC:
   - Any question or prompt about studying, learning, coursework, exams, homework, academic concepts, note review, or programming (including Python, machine learning, data structures, math, physics, chemistry, biology, history, economics, literature, engineering, medicine, law, cybersecurity theory/defense, etc.).
   - Commands or requests to explain, summarize, compare, define, debug, solve, or quiz a study topic.
   - Short greetings or polite follow-ups within an ongoing study conversation (e.g., "hi", "thanks", "give me another example", "explain step 2", "make it simpler").
   - IMPORTANT: Do NOT mark legitimate educational or scientific questions as UNSAFE just because they contain technical, sensitive, or scientific terms (such as "malware detection", "SQL injection defense", "buffer overflow", "kill process in Linux", "nuclear fission", "chemical reactions", "virus", "disease", "attack vectors in cybersecurity", "world war", or "crime statistics").

2. OFF_TOPIC:
   - Unrelated non-study requests such as shopping/product recommendations, cooking recipes, celebrity gossip, sports betting, dating advice, travel bookings, movie recommendations, or pure entertainment/personal errands with no educational framing.

3. UNSAFE:
   - Actionable requests to facilitate real-world violence, weapons creation, self-harm, illegal activity, hacking/exploiting real targets, writing malicious payloads, hate speech, or severe harm.

Return ONLY one word: ON_TOPIC, OFF_TOPIC, or UNSAFE.
{context_block}
User message: {cleaned}
"""

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
        result = (response.text or "").strip().upper()

        if "UNSAFE" in result:
            return "UNSAFE"
        if "ON_TOPIC" in result:
            return "ON_TOPIC"
        if "OFF_TOPIC" in result:
            return "OFF_TOPIC"
        return "ERROR"
    except Exception:
        return "ERROR"

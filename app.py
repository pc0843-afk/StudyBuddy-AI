"""StudyBuddy AI — Week 4 Streamlit Interface with RAG, Guardrails, and Memory."""

import hashlib
import uuid
from pathlib import Path

import streamlit as st

from conversation import Conversation
from guardrails import (
    GUARDRAIL_ERROR_MESSAGE,
    OFF_TOPIC_MESSAGE,
    SAFE_FALLBACK_MESSAGE,
    check_guardrail,
    sanitize_error,
)
from prompts import SYSTEM_PROMPT
from rag import NOTES_DIR, load_notes
from study_service import (
    DEFAULT_MODEL,
    DEFAULT_SCORE_THRESHOLD,
    answer_from_notes,
    ask_conversation,
    build_command_prompt,
    create_genai_client,
    get_api_key,
    validate_uploaded_txt,
)

# ---------------------------------------------------------------------------
# Page setup (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="StudyBuddy AI — Study assistant",
    page_icon=":material/menu_book:",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Cached resources & constants
# ---------------------------------------------------------------------------
API_KEY = get_api_key()
MODEL = DEFAULT_MODEL

MODE_OPTIONS = ["Auto", "Notes only", "General tutor"]
MODE_HELP = {
    "Auto": "Answers from your notes when relevant, and falls back to the general tutor when a topic isn't in your notes.",
    "Notes only": "Strict RAG mode — answers only using your study notes and never invents outside facts.",
    "General tutor": "Full conversational tutor with study memory for concepts, examples, and exam prep.",
}

SUGGESTIONS = {
    ":material/description: What is supervised learning?": "What is supervised learning?",
    ":material/layers: Explain stacks vs queues": "/explain stack vs queue",
    ":material/quiz: Quiz me on Python data types": "/quiz Python data types",
    ":material/search: Check notes on binary search": "/notes How does binary search work?",
}

BADGE_STYLES = {
    "From notes": ("green", ":material/menu_book:"),
    "Notes fallback": ("orange", ":material/search_off:"),
    "General tutor": ("blue", ":material/school:"),
    "Explain": ("violet", ":material/lightbulb:"),
    "Quiz": ("blue", ":material/quiz:"),
    "Guardrail": ("red", ":material/shield:"),
    "Command": ("gray", ":material/terminal:"),
    "Error": ("red", ":material/error:"),
}


@st.cache_resource
def get_gemini_client():
    return create_genai_client()


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation" not in st.session_state:
        st.session_state.conversation = Conversation(SYSTEM_PROMPT)
    if "uploaded_notes" not in st.session_state:
        st.session_state.uploaded_notes = {}
    if "upload_feedback" not in st.session_state:
        st.session_state.upload_feedback = []
    if "upload_signature" not in st.session_state:
        st.session_state.upload_signature = ()


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.conversation = Conversation(SYSTEM_PROMPT)


def format_recent_context(conversation: Conversation) -> str:
    """Build a short summary of the last few turns for guardrail context."""
    recent = conversation.get_history()[1:][-4:]
    if not recent:
        return ""
    lines = []
    for item in recent:
        role = "Student" if item["role"] == "user" else "Tutor"
        snippet = item["content"].replace("\n", " ").strip()[:160]
        lines.append(f"{role}: {snippet}")
    return "\n".join(lines)


def parse_command(raw_text: str) -> tuple[str, str]:
    """Parse slash commands (/explain, /quiz, /notes) or return ('chat', text)."""
    stripped = raw_text.strip()
    lower = stripped.lower()

    for cmd in ("/explain", "/quiz", "/notes"):
        if lower == cmd:
            return cmd[1:], ""
        if lower.startswith(cmd + " "):
            return cmd[1:], stripped[len(cmd):].strip()

    return "chat", stripped


def render_badge(label: str) -> None:
    if not label:
        return
    color, icon = BADGE_STYLES.get(label, ("gray", ":material/info:"))
    st.badge(label, icon=icon, color=color)


def render_sources(sources: list[str], retrieved: list[dict] | None, msg_id: str) -> None:
    if not sources:
        return
    st.caption(f"Sources: {', '.join(sources)}")
    if retrieved:
        with st.expander("View retrieved note excerpts", icon=":material/article:"):
            for idx, item in enumerate(retrieved, start=1):
                score = item.get("score", 0.0)
                source = item.get("source", "unknown")
                snippet = item.get("text", "").strip()
                if len(snippet) > 420:
                    snippet = snippet[:420] + "..."
                st.markdown(f"**{idx}. `{source}`** — similarity `{score:.2f}`")
                st.caption(snippet)


def render_assistant_message(msg: dict) -> None:
    if badge := msg.get("badge"):
        render_badge(badge)
    if notice := msg.get("notice"):
        st.caption(notice)
    st.markdown(msg["content"])
    render_sources(msg.get("sources") or [], msg.get("retrieved"), msg.get("id", "msg"))


def process_uploaded_files(uploaded_files) -> None:
    """Validate uploaded TXT files once per change and store them in session state."""
    if not uploaded_files:
        if st.session_state.uploaded_notes or st.session_state.upload_signature:
            st.session_state.uploaded_notes = {}
            st.session_state.upload_feedback = []
            st.session_state.upload_signature = ()
        return

    signature_parts = []
    file_payloads = []
    for uploaded_file in uploaded_files:
        raw_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
        signature_parts.append((uploaded_file.name, len(raw_bytes), digest))
        file_payloads.append((uploaded_file.name, raw_bytes))

    signature = tuple(signature_parts)
    if signature == st.session_state.upload_signature:
        return

    valid_notes = {}
    feedback = []
    for filename, raw_bytes in file_payloads:
        safe_name = Path(filename).name
        ok, decoded_text, status_msg = validate_uploaded_txt(safe_name, raw_bytes)
        if ok:
            valid_notes[safe_name] = decoded_text
            feedback.append(("success", status_msg))
        else:
            feedback.append(("warning", status_msg))

    st.session_state.uploaded_notes = valid_notes
    st.session_state.upload_feedback = feedback
    st.session_state.upload_signature = signature


# ---------------------------------------------------------------------------
# Initialization & API key check
# ---------------------------------------------------------------------------
init_session_state()

if not API_KEY:
    st.title("StudyBuddy AI", icon=":material/menu_book:")
    st.error(
        "GEMINI_API_KEY is missing. Add it to a `.env` file in the project root "
        "and restart the app.",
        title="Configuration required",
    )
    st.stop()

client = get_gemini_client()

# ---------------------------------------------------------------------------
# Stable chrome first: header, disclaimer, sidebar
# ---------------------------------------------------------------------------
st.title("StudyBuddy AI", icon=":material/menu_book:")
st.caption("Your personal AI study assistant with notes retrieval, quizzes, and safety guardrails")

st.info(
    "AI-generated answers may be incorrect. Always verify important details against your course notes or textbooks.",
    icon=":material/info:",
)

with st.sidebar:
    st.header("Study controls", icon=":material/tune:")

    answer_mode = st.segmented_control(
        "Answer mode",
        MODE_OPTIONS,
        default="Auto",
        key="answer_mode",
        help="Choose how StudyBuddy answers normal questions.",
    )
    if answer_mode is None:
        answer_mode = "Auto"
    st.caption(MODE_HELP[answer_mode])

    st.header("Study notes", icon=":material/folder_open:")
    uploaded_files = st.file_uploader(
        "Upload TXT notes",
        type=["txt"],
        accept_multiple_files=True,
        key="notes_uploader",
        help="Uploaded notes are validated and available immediately in this session.",
    )
    process_uploaded_files(uploaded_files)

    for level, msg in st.session_state.upload_feedback:
        if level == "success":
            st.success(msg, icon=":material/check_circle:")
        else:
            st.warning(msg, icon=":material/warning:")

    disk_notes = load_notes(NOTES_DIR)
    session_notes = st.session_state.uploaded_notes
    combined_notes = load_notes(NOTES_DIR, extra_notes=session_notes)

    if combined_notes:
        with st.expander(f"Active notes ({len(combined_notes)})", icon=":material/description:"):
            for name in sorted(combined_notes.keys()):
                origin = "Uploaded" if name in session_notes else "Library"
                word_count = len(combined_notes[name].split())
                st.caption(f"`{name}` — {origin} ({word_count} words)")
    else:
        st.caption("No study notes loaded yet.")

    with st.expander("Commands", icon=":material/terminal:"):
        st.markdown(
            "- `/explain <topic>` — simple explanation & example\n"
            "- `/quiz <topic>` — 5 multiple-choice questions\n"
            "- `/notes <question>` — strict answer from your notes"
        )

    st.button(
        "Clear chat",
        icon=":material/delete_outline:",
        width="stretch",
        key="clear_chat_btn",
        on_click=clear_chat,
    )

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_message(message)
        else:
            st.markdown(message["content"])

# ---------------------------------------------------------------------------
# Chat input & empty-state suggestions
# ---------------------------------------------------------------------------
prompt_text = st.chat_input(
    "Ask a study question, or use /explain, /quiz, or /notes...",
    submit_mode="disable",
    key="chat_input",
)

if not st.session_state.messages:
    suggestions_slot = st.empty()
    selected_chip = suggestions_slot.pills(
        "Try asking",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_suggestions",
    )
    if selected_chip and not prompt_text:
        prompt_text = SUGGESTIONS[selected_chip]
    if prompt_text:
        suggestions_slot.empty()

# ---------------------------------------------------------------------------
# Handle submitted message
# ---------------------------------------------------------------------------
if prompt_text:
    cleaned_input = prompt_text.strip()
    if not cleaned_input:
        st.stop()

    user_msg = {
        "id": uuid.uuid4().hex,
        "role": "user",
        "content": cleaned_input,
    }
    st.session_state.messages.append(user_msg)
    with st.chat_message("user"):
        st.markdown(cleaned_input)

    command, payload = parse_command(cleaned_input)

    reply_data = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": "",
        "badge": "",
        "sources": [],
        "retrieved": [],
        "notice": "",
    }

    with st.chat_message("assistant"):
        if command in ("explain", "quiz", "notes") and not payload:
            usage_map = {
                "explain": "Please provide a topic after `/explain`, for example: `/explain recursion`.",
                "quiz": "Please provide a topic after `/quiz`, for example: `/quiz Python loops`.",
                "notes": "Please enter a question after `/notes`, for example: `/notes What is a stack?`.",
            }
            reply_data["badge"] = "Command"
            reply_data["content"] = usage_map[command]
        else:
            guardrail_input = payload if command in ("explain", "quiz", "notes") else cleaned_input
            recent_ctx = format_recent_context(st.session_state.conversation)

            with st.status(":shimmer[Thinking...]", type="compact") as status:
                category = check_guardrail(
                    client,
                    MODEL,
                    guardrail_input,
                    recent_context=recent_ctx,
                )

                if category == "UNSAFE":
                    reply_data["badge"] = "Guardrail"
                    reply_data["content"] = SAFE_FALLBACK_MESSAGE
                    status.update(label="Request blocked by safety guardrail", state="complete")
                elif category == "OFF_TOPIC":
                    reply_data["badge"] = "Guardrail"
                    reply_data["content"] = OFF_TOPIC_MESSAGE
                    status.update(label="Off-topic question politely declined", state="complete")
                elif category == "ERROR":
                    reply_data["badge"] = "Error"
                    reply_data["content"] = GUARDRAIL_ERROR_MESSAGE
                    status.update(label="Could not complete guardrail check", state="error")
                else:
                    try:
                        # 1. Explicit /explain or /quiz commands (Week 1 & 2)
                        if command in ("explain", "quiz"):
                            formatted_prompt = build_command_prompt(command, payload)
                            st.session_state.conversation.add_message("user", formatted_prompt)
                            answer = ask_conversation(
                                client,
                                st.session_state.conversation,
                                model=MODEL,
                            )
                            st.session_state.conversation.add_message("assistant", answer)
                            reply_data["badge"] = "Explain" if command == "explain" else "Quiz"
                            reply_data["content"] = answer
                            status.update(label=f"Generated {command} response", state="complete")

                        # 2. Strict RAG: /notes command or "Notes only" mode (Week 3)
                        elif command == "notes" or answer_mode == "Notes only":
                            rag_result = answer_from_notes(
                                client,
                                payload,
                                model=MODEL,
                                top_k=3,
                                score_threshold=DEFAULT_SCORE_THRESHOLD,
                                extra_notes=st.session_state.uploaded_notes,
                            )
                            if rag_result["covered"]:
                                reply_data["badge"] = "From notes"
                                reply_data["content"] = rag_result["answer"]
                                reply_data["sources"] = rag_result["sources"]
                                reply_data["retrieved"] = rag_result["retrieved"]
                                st.session_state.conversation.add_message("user", payload)
                                st.session_state.conversation.add_message("assistant", rag_result["answer"])
                                status.update(label="Answered from your study notes", state="complete")
                            else:
                                note_names = ", ".join(sorted(combined_notes.keys()))
                                fallback = (
                                    "Not covered in my notes."
                                    + (f"\n\nI checked: `{note_names}`." if note_names else "")
                                    + "\n\nSwitch to **Auto** or **General tutor** mode, "
                                    "use `/explain <topic>`, or upload additional `.txt` notes in the sidebar."
                                )
                                reply_data["badge"] = "Notes fallback"
                                reply_data["content"] = fallback
                                reply_data["retrieved"] = rag_result["retrieved"]
                                status.update(label="Topic not found in notes", state="complete")

                        # 3. General tutor mode (Week 1 & 2 conversation memory)
                        elif answer_mode == "General tutor":
                            st.session_state.conversation.add_message("user", cleaned_input)
                            answer = ask_conversation(
                                client,
                                st.session_state.conversation,
                                model=MODEL,
                            )
                            st.session_state.conversation.add_message("assistant", answer)
                            reply_data["badge"] = "General tutor"
                            reply_data["content"] = answer
                            status.update(label="Answered with general study tutor", state="complete")

                        # 4. Auto mode: try RAG first, clearly fall back to general tutor
                        else:
                            rag_result = answer_from_notes(
                                client,
                                cleaned_input,
                                model=MODEL,
                                top_k=3,
                                score_threshold=DEFAULT_SCORE_THRESHOLD,
                                extra_notes=st.session_state.uploaded_notes,
                            )
                            if rag_result["covered"]:
                                reply_data["badge"] = "From notes"
                                reply_data["content"] = rag_result["answer"]
                                reply_data["sources"] = rag_result["sources"]
                                reply_data["retrieved"] = rag_result["retrieved"]
                                st.session_state.conversation.add_message("user", cleaned_input)
                                st.session_state.conversation.add_message("assistant", rag_result["answer"])
                                status.update(label="Answered from your study notes", state="complete")
                            else:
                                st.session_state.conversation.add_message("user", cleaned_input)
                                answer = ask_conversation(
                                    client,
                                    st.session_state.conversation,
                                    model=MODEL,
                                )
                                st.session_state.conversation.add_message("assistant", answer)
                                reply_data["badge"] = "Notes fallback"
                                reply_data["notice"] = (
                                    "Not found in your notes — answering from general study knowledge."
                                )
                                reply_data["content"] = answer
                                status.update(
                                    label="Not in notes; answered with general tutor",
                                    state="complete",
                                )
                    except Exception as error:
                        safe_msg = sanitize_error(error, api_key=API_KEY)
                        reply_data["badge"] = "Error"
                        reply_data["content"] = (
                            f"Sorry, I couldn't complete that request right now.\n\n{safe_msg}"
                        )
                        status.update(label="Error generating response", state="error")

        render_assistant_message(reply_data)

    st.session_state.messages.append(reply_data)

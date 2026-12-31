# StudyBuddy AI – AI Study Assistant & Chatbot

StudyBuddy AI is a Python-based AI study assistant powered by Google's Gemini API. It helps students understand concepts, practice quizzes, maintain conversation context, answer questions grounded in their own study notes via Retrieval-Augmented Generation (RAG), and stay focused with safety and relevance guardrails.

## Features

### Week 1 – First LLM API Call
- Integrated Google Gemini API using Python.
- Built an interactive terminal-based AI chatbot (`main.py`).
- Secure API key management using environment variables.
- Added API and network error handling.

### Week 2 – Prompt Templates and Conversation Memory
- Implemented conversation history (`conversation.py`) with automatic trimming.
- Created reusable prompts for explanations and quizzes (`prompts.py`).
- Added `/explain` and `/quiz` commands.

### Week 3 – Answer Questions from Your Own Notes
- Added support for personal `.txt` study notes (`notes/`).
- Implemented overlapping text chunking (`rag.py`).
- Generated text embeddings using `gemini-embedding-001`.
- Cached embeddings locally in `.cache/embeddings.json` to avoid repeated API calls.
- Implemented cosine similarity for semantic retrieval (top 3 chunks).
- Grounded RAG answers strictly in retrieved notes with source filenames.
- Honest `"Not covered in my notes."` fallback when relevant notes are unavailable.

### Week 4 – Streamlit UI, Guardrails, and Evaluation
- **Modern Streamlit interface (`app.py`)** using `st.chat_message`, `st.chat_input`, `st.session_state`, starter suggestion chips, status badges, and a dual light/dark theme (`.streamlit/config.toml`).
- **All previous features preserved**: normal educational conversations with memory, `/explain <topic>`, `/quiz <topic>`, and `/notes <question>`.
- **Three answer modes**:
  - **Auto** (default): answers from your notes when relevant, and clearly falls back to the general tutor when not covered in notes.
  - **Notes only**: strict RAG mode using only retrieved notes with zero outside facts.
  - **General tutor**: conversational tutoring using `Conversation` history and `SYSTEM_PROMPT`.
- **Session note uploads**: upload one or more `.txt` files from the sidebar to query them immediately alongside existing `notes/` files without modifying disk files.
- **Validation & error handling**: rejects empty, whitespace-only, binary, or non-`.txt` uploads, handles API/network/quota errors gracefully, and redacts API keys from error messages.
- **Guardrails (`guardrails.py`)**: classifies requests into `ON_TOPIC`, `OFF_TOPIC`, or `UNSAFE`, politely refusing unrelated or unsafe prompts while allowing legitimate educational/scientific/technical questions (including topics like cybersecurity defense, Linux commands, or physics).
- **Automated evaluation (`eval_questions.json` & `evaluate.py`)**: runs 12 checks across Python, Machine Learning, Data Structures, and an out-of-notes fallback, reporting keyword coverage, source attribution accuracy, and per-topic summaries.

## Tech Stack

- Python
- Streamlit
- Google Gemini API (`gemini-3.5-flash-lite` & `gemini-embedding-001`)
- Google GenAI SDK (`google-genai`)
- Python-dotenv
- Embeddings and cosine similarity
- Git and GitHub

## Project Structure

```text
StudyBuddy-AI/
├── .streamlit/
│   └── config.toml         # Light/dark Streamlit theme
├── notes/
│   ├── python.txt
│   ├── machine_learning.txt
│   └── data_structures.txt
├── .cache/                 # Local embedding cache (auto-generated)
├── app.py                  # Week 4 Streamlit web app
├── guardrails.py           # Relevance & safety guardrails + error sanitization
├── study_service.py        # Shared RAG, tutoring, and upload validation helpers
├── evaluate.py             # Automated RAG evaluation runner
├── eval_questions.json     # Evaluation dataset (12 questions)
├── main.py                 # Week 1–3 CLI chatbot
├── rag.py                  # Chunking, embeddings, caching, and retrieval
├── test_rag.py             # Week 3 retrieval test script
├── prompts.py              # System prompt and /explain, /quiz templates
├── conversation.py         # Conversation history manager
├── requirements.txt
├── .env                    # Your local Gemini API key (not committed)
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/pc0843-afk/StudyBuddy-AI.git
cd StudyBuddy-AI
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your `.env` file or expose your API key.

## Running the App

### Streamlit Web UI (Recommended)

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`).

### CLI Chatbot (Week 1–3)

```bash
python main.py
```

## Uploading Study Notes

1. Open the **Study controls** sidebar in the Streamlit app.
2. Under **Study notes**, click **Upload TXT notes** and select one or more `.txt` files.
3. Valid files are processed immediately for the current browser session and listed under **Active notes** alongside files from `notes/`.
4. Empty, whitespace-only, binary, or non-`.txt` files are safely skipped with a warning.
5. Uploaded notes are kept in session state (they do not overwrite your `notes/` folder). To add permanent notes, place `.txt` files directly inside `notes/`.

## Available Chat Commands

| Command | Description |
|---|---|
| `/explain <topic>` | Explains a concept with definition, key points, example, and summary |
| `/quiz <topic>` | Generates 5 multiple-choice practice questions with answers |
| `/notes <question>` | Answers strictly from your active study notes (existing + uploaded) |
| Normal message | Handled based on the selected sidebar mode (`Auto`, `Notes only`, `General tutor`) |

Use **Clear chat** in the sidebar to reset the conversation history and memory.

## Evaluation & Testing

Run the automated RAG evaluation suite (12 questions across Python, Machine Learning, Data Structures, and an out-of-notes fallback):

```bash
python evaluate.py
```

The script prints `PASS` or `FAIL` for every test along with similarity scores, source attribution accuracy, and a final `passed/total` summary without exposing your API key.

### Evaluation Results & Improvement

- **Baseline run** (`threshold=0.55`, flat cutoff): `11/12 (91.7%)`.
  - `py-02` failed because the answer was over-shortened (`"Functions are defined using def."`) and omitted `"reusable"`.
  - Secondary unrelated note files leaked into source citations (`ml-01` cited `python.txt` despite a `0.136` similarity gap; `py-01` cited `data_structures.txt`).
- **Fixes applied** in `study_service.py`:
  - Refined the RAG prompt to preserve complete definitions, key properties, and examples from the notes.
  - Added a relative score margin (`DEFAULT_RELATIVE_MARGIN = 0.08`) and tuned `DEFAULT_SCORE_THRESHOLD` to `0.57`.
- **Re-run after fixes**: **`12/12 passed (100.0%)`**, with `11/11` clean single-file source attributions and accurate out-of-notes fallback (`fb-01` top score `0.542 < 0.57`).

You can also run the Week 3 retrieval test:

```bash
python test_rag.py
```

## Known Limitations

- Supports plain-text `.txt` study notes only (no PDF or DOCX parsing yet).
- Uploaded notes in the Streamlit app persist only for the current browser session.
- Chat history is stored in Streamlit session state and resets on full page refresh or app restart.
- Requires an active internet connection and a valid Gemini API key.
- Gemini free-tier rate limits (e.g., 15 requests/minute) may temporarily throttle rapid questions or back-to-back evaluation runs.
- AI-generated answers can still contain mistakes—always verify important details against official course materials.

## Internship

This project was built during the remote [Generative AI Internship](https://www.skill-me-intern.in/internships/generative-ai) at [SkillMe](https://www.skill-me.intern.in/).

[![SkillMe Generative AI Internship](https://img.shields.io/static/v1?label=SkillMe&message=Generative%20AI%20Internship&color=4f46e5)](https://www.skill-me.intern.in/portfolio.html?student_id=4341)

**Approved milestones:** Week 1, Week 2, and Week 3.

**Week 4:** Completed — awaiting review.

**Verified Proof of Work:**

https://www.skill-me.intern.in/portfolio.html?student_id=4341


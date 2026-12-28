# StudyBuddy AI – AI Study Assistant & Chatbot

StudyBuddy AI is a Python-based AI study assistant powered by Google's Gemini API. It helps students understand concepts, practice quizzes, maintain conversation context, and answer questions using their own study notes through a simple Retrieval-Augmented Generation (RAG) pipeline.

## Features

### Week 1 – First LLM API Call
- Integrated Google Gemini API using Python.
- Built an interactive terminal-based AI chatbot.
- Secure API key management using environment variables.
- Added API and network error handling.

### Week 2 – Prompt Templates and Conversation Memory
- Implemented conversation history.
- Created reusable prompts for explanations and quizzes.
- Added `/explain` and `/quiz` commands.
- Managed context length by trimming older messages.

### Week 3 – Answer Questions from Your Own Notes
- Added support for personal `.txt` study notes.
- Implemented overlapping text chunking.
- Generated text embeddings using Google's embedding API.
- Cached embeddings to avoid unnecessary repeated API calls.
- Implemented cosine similarity for semantic retrieval.
- Retrieved the top 3 relevant chunks.
- Added a grounded RAG prompt to answer using retrieved notes only.
- Displayed source filenames with answers.
- Added an honest "Not covered in my notes" response.

## Tech Stack

- Python
- Google Gemini API
- Google GenAI SDK (`google-genai`)
- Python-dotenv
- Embeddings and cosine similarity
- Git and GitHub

## Project Structure

```text
StudyBuddy-AI/
├── notes/
│   ├── python.txt
│   ├── machine_learning.txt
│   └── data_structures.txt
├── .cache/
├── main.py
├── rag.py
├── test_rag.py
├── prompts.py
├── conversation.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/pc0843-afk/StudyBuddy-AI.git
cd StudyBuddy-AI
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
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

### 5. Add your study notes

Place your `.txt` study notes inside the `notes/` folder.

### 6. Run StudyBuddy

```bash
python main.py
```

## Available Commands

| Command | Description |
|---|---|
| `/explain topic` | Explains a concept |
| `/quiz topic` | Generates practice questions |
| `/notes question` | Answers using your study notes |
| `quit` | Exits the application |

## Testing

Run the retrieval test:

```bash
python test_rag.py
```

Example questions:

```text
/notes What is supervised learning?
/notes What is a stack?
/notes Explain quantum computing.
```

The assistant retrieves relevant notes, displays their source filenames, and responds that information is not covered when relevant notes cannot be found.

## Limitations

- Supports plain-text `.txt` study notes.
- Retrieval quality depends on the content and relevance of uploaded notes.
- Requires an active internet connection and a valid Gemini API key.
- Answers may still contain errors and should be verified.

## Internship

This project is being developed during the remote [Generative AI Internship](https://www.skill-me-intern.in/internships/generative-ai) at [SkillMe](https://www.skill-me-intern.in/).

**Approved milestones:** Week 1 and Week 2.

**Verified Proof of Work:**  
https://www.skill-me-intern.in/portfolio.html?student_id=4341


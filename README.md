
# StudyBuddy AI – AI Study Assistant

StudyBuddy AI is a Python-based AI study assistant powered by Google's Gemini API. It helps students understand concepts, generate practice quizzes, and maintain context across conversations.

## Features

- AI-powered answers to study-related questions.
- Conversation memory using message history.
- Context-aware follow-up questions.
- Reusable system prompt for consistent responses.
- `/explain <topic>` – Explains concepts in simple language.
- `/quiz <topic>` – Generates multiple-choice practice questions.
- Automatic conversation history trimming to the latest 10 messages.
- Secure API key management using environment variables.
- API error handling.
- Continuous interactive chat until the user types `quit`.

## Technologies

- Python
- Google Gemini API
- google-genai
- python-dotenv

## Project Structure

```text
StudyBuddy-AI/
├── main.py
├── prompts.py
├── conversation.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Setup

1. Clone this repository:

   ```bash
   git clone https://github.com/pc0843-afk/StudyBuddy-AI.git
   ```

2. Open the project folder:

   ```bash
   cd StudyBuddy-AI
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file and add your Gemini API key:

   ```env
   GEMINI_API_KEY=your_api_key
   ```

5. Run the application:

   ```bash
   python main.py
   ```

## Available Commands

| Command | Description |
|---|---|
| `/explain machine learning` | Explains a topic |
| `/quiz machine learning` | Generates a practice quiz |
| `quit` | Exits the chatbot |

## Internship Milestones

### Week 1 – First LLM API Call
- Integrated the Google Gemini API.
- Built the initial Python study chatbot.
- Completed and received approval for the Week 1 milestone.

### Week 2 – Prompt Templates and Conversation Memory
- Created reusable system instructions.
- Implemented conversation history using a Conversation class.
- Added user and assistant message tracking.
- Implemented context-aware follow-up questions.
- Added reusable explanation and quiz prompt templates.
- Implemented `/explain` and `/quiz` commands.
- Added automatic conversation history trimming.
- Tested multi-turn conversations and memory retention.

## Verified Week 1 Achievement

[SkillMe Verified Proof of Work](https://www.skill-me-intern.in/portfolio.html?student_id=4341)

## Author

Priya Chaubey

GitHub: https://github.com/pc0843-afk

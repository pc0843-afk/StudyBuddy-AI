# StudyBuddy AI – AI Study Assistant

StudyBuddy AI is a Python-based study chatbot powered by Google's Gemini API.

## Features
- Answers study-related questions.
- Uses Gemini API for AI-generated responses.
- Secure API key management using environment variables.
- Handles API errors.
- Supports continuous conversation until the user types quit.

## Technologies
- Python
- Google Gemini API
- google-genai
- python-dotenv

## Setup

1. Clone this repository.
2. Install dependencies:

   pip install -r requirements.txt

3. Create a `.env` file and add:

   GEMINI_API_KEY=your_api_key

4. Run:

   python main.py
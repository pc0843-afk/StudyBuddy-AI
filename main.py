
import os
from dotenv import load_dotenv
from google import genai

# Load API key securely
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

client = genai.Client(api_key=api_key)

def ask_llm(prompt):
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=(
                "You are StudyBuddy, a helpful study assistant "
                "for a college student. Explain concepts clearly "
                "and simply.\n\n" + prompt
            )
        )
        return response.text or "Sorry, I could not generate an answer."

    except Exception as error:
        print(f"\nSomething went wrong: {error}")
        return "Please check your API key, internet connection, and try again."

def main():
    print("=" * 45)
    print("       Welcome to StudyBuddy!")
    print("       Your AI Study Assistant")
    print("=" * 45)
    print("Ask any study question. Type 'quit' to exit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "quit":
            print("StudyBuddy: Goodbye! Happy learning!")
            break

        if not question:
            print("StudyBuddy: Please enter a question.")
            continue

        answer = ask_llm(question)
        print("\nStudyBuddy:", answer, "\n")

if __name__ == "__main__":
    main()
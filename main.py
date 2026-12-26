
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import SYSTEM_PROMPT, explain_concept, quiz_me
from conversation import Conversation

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

client = genai.Client(api_key=api_key)
conversation = Conversation(SYSTEM_PROMPT)


def ask_llm():
    try:
        history = []

        for message in conversation.get_history()[1:]:
            role = message["role"]

            if role == "assistant":
                role = "model"

            history.append({
                "role": role,
                "parts": [{"text": message["content"]}]
            })

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return response.text or "Sorry, I could not generate an answer."

    except Exception as error:
        print(f"\nSomething went wrong: {error}")
        return "Please check the error and try again."


def main():
    print("=" * 45)
    print("       Welcome to StudyBuddy!")
    print("       Your AI Study Assistant")
    print("=" * 45)

    print("\nCommands:")
    print("/explain <topic> - Explain a topic")
    print("/quiz <topic> - Generate a quiz")
    print("quit - Exit\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "quit":
            print("StudyBuddy: Goodbye! Happy learning!")
            break

        if not question:
            print("StudyBuddy: Please enter a question.")
            continue

        if question.startswith("/explain "):
            topic = question.replace("/explain ", "", 1).strip()
            if not topic:
                print("Please enter a topic.")
                continue
            question = explain_concept(topic)

        elif question.startswith("/quiz "):
            topic = question.replace("/quiz ", "", 1).strip()
            if not topic:
                print("Please enter a topic.")
                continue
            question = quiz_me(topic)

        conversation.add_message("user", question)

        answer = ask_llm()

        print("\nStudyBuddy:", answer, "\n")

        conversation.add_message("assistant", answer)
        conversation.trim_history(max_messages=10)


if __name__ == "__main__":
    main()

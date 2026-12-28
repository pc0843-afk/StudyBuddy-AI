
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from prompts import SYSTEM_PROMPT, explain_concept, quiz_me
from conversation import Conversation
from rag import retrieve

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Check your .env file.")

client = genai.Client(api_key=api_key)
conversation = Conversation(SYSTEM_PROMPT)

MODEL = "gemini-3.5-flash-lite"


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
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        return response.text or "Sorry, I could not generate an answer."

    except Exception as error:
        print(f"\nSomething went wrong: {error}")
        return "Please check the error and try again."


def answer_from_notes(question):
    try:
        results = retrieve(question, top_k=3)

        if not results:
            return "Not covered in my notes."

        # Filter out weak matches
        relevant_results = [
            item for item in results
            if item["score"] >= 0.55
        ]

        if not relevant_results:
            return "Not covered in my notes."

        # Build context from retrieved notes
        context = "\n\n".join(
            f"Source: {item['source']}\n{item['text']}"
            for item in relevant_results
        )

        prompt = f"""
You are StudyBuddy, an AI study assistant.

Answer the question using ONLY the study notes below.

If the answer is not present in the notes, reply exactly:
Not covered in my notes.

Do not use outside knowledge or invent information.

STUDY NOTES:
{context}

QUESTION:
{question}

ANSWER:
"""

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        answer = response.text or "Not covered in my notes."

        # Collect source filenames
        source_names = []

        for item in relevant_results:
            if item["source"] not in source_names:
                source_names.append(item["source"])

        source_text = ", ".join(source_names)

        return f"{answer}\n\nSources: {source_text}"

    except Exception as error:
        print(f"\nRAG error: {error}")
        return "Sorry, I could not answer from your notes."


def main():
    print("=" * 45)
    print("       Welcome to StudyBuddy!")
    print("       Your AI Study Assistant")
    print("=" * 45)

    print("\nCommands:")
    print("/explain <topic> - Explain a topic")
    print("/quiz <topic> - Generate a quiz")
    print("/notes <question> - Ask from your study notes")
    print("quit - Exit\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "quit":
            print("StudyBuddy: Goodbye! Happy learning!")
            break

        if not question:
            print("StudyBuddy: Please enter a question.")
            continue

        # Week 3: Ask questions from personal notes
        if question.startswith("/notes"):
            notes_question = question[len("/notes"):].strip()

            if not notes_question:
                print("StudyBuddy: Please enter a question after /notes.")
                continue

            answer = answer_from_notes(notes_question)

            print("\nStudyBuddy:", answer, "\n")
            continue

        # Week 1: Explain a concept
        if question.startswith("/explain "):
            topic = question.replace("/explain ", "", 1).strip()

            if not topic:
                print("Please enter a topic.")
                continue

            question = explain_concept(topic)

        # Week 2: Generate a quiz
        elif question.startswith("/quiz "):
            topic = question.replace("/quiz ", "", 1).strip()

            if not topic:
                print("Please enter a topic.")
                continue

            question = quiz_me(topic)

        # Normal chatbot conversation
        conversation.add_message("user", question)

        answer = ask_llm()

        print("\nStudyBuddy:", answer, "\n")

        conversation.add_message("assistant", answer)


if __name__ == "__main__":
    main()

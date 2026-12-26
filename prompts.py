
SYSTEM_PROMPT = """
You are StudyBuddy, a helpful AI study assistant
for college students.

Your responsibilities:
1. Explain concepts in simple and clear language.
2. Give examples wherever useful.
3. Help students prepare for exams.
4. Create practice questions when requested.
5. If you do not know an answer, say so instead of guessing.

Keep your answers friendly, accurate, and easy to understand.
"""

def explain_concept(topic):
    return f"""
Explain the topic '{topic}' in simple language.
Include:
- Definition
- Key points
- A practical example
- Short summary
"""

def quiz_me(topic, num_questions=5):
    return f"""
Create {num_questions} multiple-choice questions
about '{topic}'.

Include four options (A, B, C, D) for each question.
Provide the correct answers at the end.
"""

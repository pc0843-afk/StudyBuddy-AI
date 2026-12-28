
class Conversation:
    def __init__(self, system_prompt):
        self.messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

    def add_message(self, role, content):
        self.messages.append({
            "role": role,
            "content": content
        })
        self.trim_history(max_messages=10)

    def get_history(self):
        return self.messages

    def trim_history(self, max_messages=10):
        system_message = self.messages[0]
        recent_messages = self.messages[1:]

        self.messages = (
            [system_message] + recent_messages[-max_messages:]
        )

"""
Responsible for maintaining the conversation
"""

from langchain_core.messages import HumanMessage, AIMessage

class ChatHistory:

    def __init__(self):
        self.messages = []

    def add_user_message(self, message):
        self.messages.append(HumanMessage(content=message))

    def add_ai_message(self, message):
        self.messages.append(AIMessage(content=message))

    def get_messages(self):
        return self.messages
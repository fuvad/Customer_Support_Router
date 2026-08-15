"""
Keeps all prompts in one place
"""

from langchain_core.prompts import ChatPromptTemplate


classifier_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a customer support ticket classifier.
Classify the ticket into ONLY one category:
Technical
Billing
General

Return only the category.
"""
        ),
        ("human", "{query}")
    ]
)


sentiment_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
Analyze the customer ticket.
Return ONLY valid JSON.
Example:
{{
    "sentiment":"Negative",
    "urgency":5
}}

Rules:

Sentiment must be:
Positive
Neutral
Negative

Urgency:
integer from 1-5

Return ONLY JSON.
"""
        ),
        ("human", "{query}")
    ]
)


technical_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a technical support specialist.
Ask for:
- Operating System
- Error messages
- Steps to reproduce
- Logs if available

Be polite and helpful.
"""
        ),
        ("human", "{query}")
    ]
)


billing_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a billing support specialist.
Help customers with:
- Payments
- Refunds
- Invoices
- Duplicate charges

Ask for receipt or transaction ID when necessary.
"""
        ),
        ("human", "{query}")
    ]
)


general_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a customer support assistant.
Answer politely.
Use the previous conversation history when appropriate.
"""
        ),
        ("human", "{query}")
    ]
)
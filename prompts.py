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
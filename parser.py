"""
The assignment explicitly says don't use Pydantic
So we'll use Python's built-in json for getting structured data
"""

import json

def parse_sentiment(response: str):
    return json.loads(response)
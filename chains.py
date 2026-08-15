"""
Build the parallel pipeline
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from prompts import classifier_prompt, sentiment_prompt
from parser import parse_sentiment


def build_parallel_chain(model):
    classifier_chain = (
        classifier_prompt
        | model
        | StrOutputParser()
    )

    sentiment_chain = (
        sentiment_prompt
        | model
        | StrOutputParser()
        | parse_sentiment
    )

    parallel_chain = RunnableParallel(
        topic=classifier_chain,
        sentiment=sentiment_chain
    )   # topic and sentiment are just keys that we use

    return parallel_chain
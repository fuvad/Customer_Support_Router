from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch
from prompts import technical_prompt, billing_prompt, general_prompt


def build_router(model):
    technical_chain = (
        technical_prompt
        | model
        | StrOutputParser()
    )

    billing_chain = (
        billing_prompt
        | model
        | StrOutputParser()
    )

    general_chain = (
        general_prompt
        | model
        | StrOutputParser()
    )

    router = RunnableBranch(
        (
            lambda x: "technical" in x["topic"].lower(),
            technical_chain,
        ),
        (
            lambda x: "billing" in x["topic"].lower(),
            billing_chain,
        ),
        general_chain
    )

    return router
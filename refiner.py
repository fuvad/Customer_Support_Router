from langchain_core.output_parsers import StrOutputParser
from prompts import tone_refiner_prompt

def build_refiner(model):
    refiner = (
        tone_refiner_prompt
        | model
        | StrOutputParser()
    )

    return refiner
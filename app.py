from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from history import ChatHistory
from chains import build_parallel_chain
from router import build_router
from refiner import build_refiner

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

parallel_chain = build_parallel_chain(model)
router = build_router(model)
refiner = build_refiner(model)

history = ChatHistory()

print("=" * 50)
print("Customer Support Terminal")
print("Type 'exit' to quit.")
print("=" * 50)

while True:

    query = input("\nYou : ")
    if query.lower() == "exit":
        break

    history.add_user_message(query)
    
    # Run both chains in parallel
    result = parallel_chain.invoke({"query": query})
    
    # Add router
    draft = router.invoke(
        {
            "topic": result["topic"],
            "query": query
        }
    )
    
    # Final Response chain after Refining
    final_response = refiner.invoke(
        {
            "draft": draft,
            "sentiment": result["sentiment"]["sentiment"],
            "urgency": result["sentiment"]["urgency"]
        }
    )

    # print("\nTopic:")
    # print(result["topic"])

    # print("\nSentiment:")
    # print(result["sentiment"])
    
    # print("\nDraft Response:\n")
    # print(draft)
    
    print("\nAssistant:\n")
    print(final_response)
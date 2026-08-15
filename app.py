from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from history import ChatHistory
from chains import build_parallel_chain
from router import build_router
from refiner import build_refiner
import argparse     # lets our program accept command-line arguments when you run it (runs when we add --debug)
from debug import print_debug

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

parallel_chain = build_parallel_chain(model)
router = build_router(model)
refiner = build_refiner(model)

parser = argparse.ArgumentParser()  # creates an object that knows how to read arguments from the command line
parser.add_argument(    # Define an argument
    "--debug",      # Tells that my program supports an optional argument called --debug
    action="store_true",        # If --debug is present → store True
    help="Print intermediate chain outputs"    # This is shown when someone runs python app.py --help
)
args = parser.parse_args()      # This reads whatever the user typed after python app.py

history = ChatHistory()

print("=" * 50)
print("Customer Support Terminal")
print("Type 'exit' to quit.")
print("=" * 50)

while True:
    query = input("\nYou : ")
    if query.lower() == "exit":
        break
    
    # Get previous conversation
    messages = history.get_messages()
    
    # Run both chains in parallel
    result = parallel_chain.invoke(
        {
            "query": query
        }
    )
    
    # Add router
    draft = router.invoke(
        {
            "topic": result["topic"],
            "query": query,
            "history": messages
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
    
    # Add User Query
    history.add_user_message(query)
    
    # Add AI Response as well
    history.add_ai_message(final_response)
    
    # Add Debugger
    if args.debug:
        print_debug(
            topic=result["topic"],
            sentiment=result["sentiment"],
            draft=draft,
            final_response=final_response
        )

    # print("\nTopic:")
    # print(result["topic"])

    # print("\nSentiment:")
    # print(result["sentiment"])
    
    # print("\nDraft Response:\n")
    # print(draft)
    
    print("\nAssistant:\n")
    print(final_response)
from src.agents import evaluation_chain


question = "Explain Python decorators."
topic = "Python"
difficulty = "easy"
answer = (
    "A decorator is a function that wraps another function "
    "and adds extra behavior without changing the original function."
)


result = evaluation_chain.invoke(
    {
        "question": question,
        "topic": topic,
        "difficulty": difficulty,
        "answer": answer,
    }
)

print(result)
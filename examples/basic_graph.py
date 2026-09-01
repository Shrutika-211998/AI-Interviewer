from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    message: str


def first_node(state: State):
    return {"message": state["message"] + " → First Node"}


def second_node(state: State):
    return {"message": state["message"] + " → Second Node"}


builder = StateGraph(State)

builder.add_node("first", first_node)
builder.add_node("second", second_node)

builder.add_edge(START, "first")
builder.add_edge("first", "second")
builder.add_edge("second", END)

graph = builder.compile()

result = graph.invoke({"message": "Start"})

print(result)
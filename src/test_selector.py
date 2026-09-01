from src.graph.basic_state_graph import question_selector_node


# Test the question selector without making an LLM API call.
fake_state = {
    "interview_plan": {
        "questions": [
            {
                "topic": "Python",
                "difficulty": "easy",
                "question": "Explain Python decorators.",
                "reason": "Tests Python fundamentals.",
            },
            {
                "topic": "LangGraph",
                "difficulty": "medium",
                "question": "How does StateGraph work?",
                "reason": "Tests LangGraph knowledge.",
            },
        ]
    },
    "current_question_index": 0,
}

result = question_selector_node(fake_state)

print(result)
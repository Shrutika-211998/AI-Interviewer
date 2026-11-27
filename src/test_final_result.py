from src.agents import AnswerEvaluation, EvaluationRecord
from src.graph.basic_state_graph import final_result_node


# Test final result calculation without making an LLM API call.
fake_state = {
    "interview_config": {"total_questions": 2},
    "evaluation_history": [
        EvaluationRecord(
            question="Explain Python decorators.",
            topic="Python",
            difficulty="easy",
            answer="A decorator modifies the behavior of a function.",
            evaluation=AnswerEvaluation(
                score=8,
                correctness="Good",
                strengths=["Good Python knowledge"],
                weaknesses=["Could explain concurrency better"],
                feedback="Good answer.",
            ),
        ),
        EvaluationRecord(
            question="How does StateGraph work?",
            topic="LangGraph",
            difficulty="medium",
            answer="StateGraph manages state between nodes.",
            evaluation=AnswerEvaluation(
                score=6,
                correctness="Mostly correct",
                strengths=["Understands LangGraph basics"],
                weaknesses=["Limited depth"],
                feedback="Needs deeper understanding.",
            ),
        ),
    ]
}

result = final_result_node(fake_state)

print(result)
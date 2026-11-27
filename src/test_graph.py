from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from src.graph.basic_state_graph import USE_MOCKS, graph, open_interview_graph


def run_test():
    if not USE_MOCKS:
        raise RuntimeError("Run the graph smoke test with USE_MOCKS=true.")
    initial_state = {
        "interview_config": {
            "total_questions": 5,
            "difficulty_distribution": {
                "easy": 1,
                "medium": 3,
                "hard": 1,
            },
            "minimum_questions_per_topic": 1,
        },

        "current_question_index": 0,
        "session_id": "test-001",

        "cv_file_path": "data/cv/Shrutika Shripat-CV.pdf",
        "jd_file_path": "data/jd/AI_Engineer_Job_Description.pdf",

        "candidate_profile": {},
        "jd_requirements": {},
        "interview_plan": {},

        "current_question": "",
        "current_answer": "",
        "current_topic": "",
        "current_difficulty": "",

        "question_history": [],
        "evaluation_history": [],

        "interview_status": "not_started",
        "final_result": {},
    }

    config = {"configurable": {"thread_id": "test-001"}}
    state = graph.invoke(initial_state, config=config)
    assert state["current_question_type"] == "introduction"

    def answer(text):
        graph.update_state(config, {"current_answer": text})
        return graph.invoke(None, config=config)

    assert answer("I am a Python developer.")["current_question_type"] == "primary"
    first_probe = answer("A function wrapper.")
    assert first_probe["current_question_type"] == "follow_up"
    assert first_probe["current_parent_question_id"] == "q-1"
    assert answer("Sorry, I don’t know.")["current_question_type"] == "primary"
    after_skip = answer("I don't know.")
    assert after_skip["current_question_type"] == "primary"
    assert after_skip["current_question_id"] == "q-3"

    for _ in range(3):
        state = answer("A detailed answer for the mock evaluator. " * 3)

    assert state["interview_status"] == "completed"
    report = state["final_result"]
    assert report["total_questions"] == 5
    assert report["questions_answered"] == 4
    assert report["questions_skipped"] == 1
    assert [q["skipped"] for q in report["question_evaluations"]].count(True) == 2
    assert len(report["question_evaluations"]) == 6
    assert report["overall_score"] == 4.6
    assert report["practice_plan"][0]["topic"] == "RAG"
    assert report["practice_plan"][0]["example_answer"]
    assert len(report["practice_plan"]) == 3
    assert "recommendation" not in report
    assert any(topic["status"] == "Revise this topic" for topic in report["topic_feedback"])
    return state


def test_resume_after_reopen():
    """A fresh backend must resume the same paused follow-up turn."""
    config = {"configurable": {"thread_id": uuid4().hex}}
    initial_state = {
        "interview_config": {
            "total_questions": 1,
            "difficulty_distribution": {"easy": 1},
            "minimum_questions_per_topic": 1,
        }
    }

    with TemporaryDirectory() as temp:
        database = Path(temp) / "interviews.sqlite"
        with open_interview_graph(database) as first_backend:
            first_backend.invoke(initial_state, config=config)
            first_backend.update_state(config, {"current_answer": "I work with Python."})
            first_backend.invoke(None, config=config)
            first_backend.update_state(config, {"current_answer": "A function wrapper."})
            paused = first_backend.invoke(None, config=config)
            assert paused["current_question_type"] == "follow_up"

        with open_interview_graph(database) as restarted_backend:
            restored = restarted_backend.get_state(config).values
            assert restored["current_turn_id"] == paused["current_turn_id"]
            assert restored["current_question_id"] == "q-1-f1"
            restarted_backend.update_state(
                config, {"current_answer": "A detailed mock answer. " * 5}
            )
            finished = restarted_backend.invoke(None, config=config)
            assert finished["interview_status"] == "completed"

        with open_interview_graph(database) as restarted_backend:
            report = restarted_backend.get_state(config).values["final_result"]
            assert report["questions_answered"] == 1
            assert len(report["question_evaluations"]) == 2


if __name__ == "__main__":
    run_test()
    test_resume_after_reopen()
    print("Graph and checkpoint smoke tests passed.")

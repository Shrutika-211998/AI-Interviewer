from src.graph.basic_state_graph import graph


def run_test():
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

    return graph.invoke(initial_state)


if __name__ == "__main__":
    result = run_test()
    print(result)
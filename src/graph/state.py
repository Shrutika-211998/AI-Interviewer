from typing import TypedDict, Any

class InterviewConfig(TypedDict):
    total_questions: int
    difficulty_distribution: dict[str, int]
    minimum_questions_per_topic: int

class InterviewState(TypedDict):
    interview_config: InterviewConfig
    session_id: str

    candidate_profile: dict[str, Any]
    jd_requirements: dict[str, Any]
    interview_plan: Any

# Track which question from the interview plan is currently active.
    current_question_index: int
    current_question: str
    current_answer: str

    current_topic: str
    current_difficulty: str

    question_history: list[dict[str, Any]]
    evaluation_history: list[Any]            ## Store structured evaluation results for every answered question.

    interview_status: str
    final_result: dict[str, Any]

    cv_text: str
    jd_text: str
    cv_file_path: str
    jd_file_path: str
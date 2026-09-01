import os

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.file_parser import extract_text_from_pdf
from src.graph.state import InterviewState
from src.agents import (
    AnswerEvaluation,
    CandidateProfile,
    EvaluationRecord,
    InterviewPlan,
    InterviewQuestion,
    JobDescription,
    cv_chain,
    evaluation_chain,
    jd_chain,
    question_planner_chain,
)


load_dotenv()

# Use mock agents when USE_MOCKS=true in .env.
# Set USE_MOCKS=false to use real Gemini agents.
USE_MOCKS = os.getenv("USE_MOCKS", "true").lower() == "true"


# ---------------------------------------------------------
# CV NODE
# ---------------------------------------------------------

# Extract and analyze the candidate's CV.
def cv_node(state: InterviewState):
    if USE_MOCKS:
        return {
            "cv_text": "Mock CV text for development testing.",
            "candidate_profile": {
                "name": "Test Candidate",
                "skills": ["Python", "RAG", "LangGraph"],
                "experience": ["3 years Python development"],
                "projects": ["Document question-answering project"],
                "education": [
                    "Bachelor's degree in Computer Science"
                ],
            },
        }

    cv_text = extract_text_from_pdf(
        state["cv_file_path"]
    )

    profile = cv_chain.invoke({
        "cv_text": cv_text
    })

    return {
        "cv_text": cv_text,
        "candidate_profile": profile.model_dump(),
    }


# ---------------------------------------------------------
# JD NODE
# ---------------------------------------------------------

# Extract and analyze the job description.
def jd_node(state: InterviewState):
    if USE_MOCKS:
        return {
            "jd_text": "Mock JD text for development testing.",
            "jd_requirements": {
                "required_skills": [
                    "Python",
                    "LangGraph",
                    "LangChain",
                ],
                "preferred_skills": [
                    "RAG",
                    "Vector databases",
                ],
                "responsibilities": [
                    "Build AI-powered applications",
                    "Develop LLM workflows",
                    "Design backend services",
                ],
                "experience": [
                    "3+ years of experience"
                ],
            },
        }

    jd_text = extract_text_from_pdf(
        state["jd_file_path"]
    )

    requirements = jd_chain.invoke({
        "jd_text": jd_text
    })

    return {
        "jd_text": jd_text,
        "jd_requirements": requirements.model_dump(),
    }


# ---------------------------------------------------------
# INTERVIEW PLAN VALIDATION
# ---------------------------------------------------------

# Validate that the generated interview plan matches
# the configuration supplied by the interviewer.
def validate_interview_plan(plan, config):
    questions = plan.questions

    # Check total number of questions.
    if len(questions) != config["total_questions"]:
        raise ValueError(
            f"Expected {config['total_questions']} questions, "
            f"but got {len(questions)}"
        )

    # Count questions by difficulty.
    difficulty_counts = {
        "easy": 0,
        "medium": 0,
        "hard": 0,
    }

    for question in questions:
        if question.difficulty not in difficulty_counts:
            raise ValueError(
                f"Invalid difficulty: {question.difficulty}"
            )

        difficulty_counts[question.difficulty] += 1

    # Check difficulty distribution.
    if difficulty_counts != config["difficulty_distribution"]:
        raise ValueError(
            "Invalid difficulty distribution. "
            f"Expected {config['difficulty_distribution']}, "
            f"got {difficulty_counts}"
        )

    return plan


# ---------------------------------------------------------
# QUESTION PLANNER NODE
# ---------------------------------------------------------

# Generate the complete interview plan.
def question_planner_node(state: InterviewState):
    if USE_MOCKS:
        # Mock questions used only for local testing.
        mock_questions = [
            InterviewQuestion(
                topic="Python",
                difficulty="easy",
                question="Explain Python decorators.",
                reason="Tests Python fundamentals.",
            ),
            InterviewQuestion(
                topic="RAG",
                difficulty="medium",
                question="Explain the retrieval step in a RAG system.",
                reason="Tests RAG knowledge.",
            ),
            InterviewQuestion(
                topic="LangGraph",
                difficulty="medium",
                question="How does LangGraph manage state between nodes?",
                reason="Tests LangGraph workflow knowledge.",
            ),
            InterviewQuestion(
                topic="LangChain",
                difficulty="medium",
                question="How does LangChain complement LangGraph?",
                reason="Tests LangChain knowledge.",
            ),
            InterviewQuestion(
                topic="System Design",
                difficulty="hard",
                question="How would you design a production RAG system?",
                reason="Tests advanced AI system design.",
            ),
        ]

        total_questions = state["interview_config"]["total_questions"]

        # Use the first N mock questions for local testing.
        # The default test configuration contains five questions.
        if total_questions > len(mock_questions):
            raise ValueError(
                "Mock planner currently supports a maximum of "
                f"{len(mock_questions)} questions."
            )

        plan = InterviewPlan(
            questions=mock_questions[:total_questions]
        )

    else:
        # Real Gemini-based interview planning.
        plan = question_planner_chain.invoke(
            {
                "candidate_profile": state["candidate_profile"],
                "jd_requirements": state["jd_requirements"],
                "interview_config": state["interview_config"],
            }
        )

    validate_interview_plan(
        plan,
        state["interview_config"],
    )

    return {
        "interview_plan": plan,
    }


# ---------------------------------------------------------
# QUESTION SELECTOR NODE
# ---------------------------------------------------------

# Select the question corresponding to the current index.
def question_selector_node(state: InterviewState):
    plan = state["interview_plan"]
    index = state["current_question_index"]

    question = plan.questions[index]

    return {
        "current_question": question.question,
        "current_topic": question.topic,
        "current_difficulty": question.difficulty,
        "interview_status": "in_progress",
    }


# ---------------------------------------------------------
# ANSWER INPUT NODE
# ---------------------------------------------------------

# Process the answer supplied by the API.
def answer_input_node(state: InterviewState):
    answer = state["current_answer"].strip()

    if not answer:
        raise ValueError("Answer cannot be empty.")

    # Store the question and answer in interview history.
    history_record = {
        "question": state["current_question"],
        "topic": state["current_topic"],
        "difficulty": state["current_difficulty"],
        "answer": answer,
    }

    return {
        "current_answer": answer,
        "question_history": [
            *state["question_history"],
            history_record,
        ],
    }


# ---------------------------------------------------------
# EVALUATION HELPERS
# ---------------------------------------------------------

# Append a new evaluation without deleting previous evaluations.
def append_evaluation(history, evaluation):
    return [
        *history,
        evaluation,
    ]


# ---------------------------------------------------------
# EVALUATION NODE
# ---------------------------------------------------------

# Evaluate the candidate's answer.
def evaluation_node(state: InterviewState):
    if USE_MOCKS:
        evaluation = AnswerEvaluation(
            score=8,
            correctness="Good technical answer.",
            strengths=[
                "Clear explanation",
                "Relevant concepts",
            ],
            weaknesses=[
                "Could provide more depth"
            ],
            feedback=(
                "Good answer. Add a practical example "
                "for a stronger response."
            ),
        )

    else:
        evaluation = evaluation_chain.invoke(
            {
                "question": state["current_question"],
                "topic": state["current_topic"],
                "difficulty": state["current_difficulty"],
                "answer": state["current_answer"],
            }
        )

    record = EvaluationRecord(
        question=state["current_question"],
        topic=state["current_topic"],
        difficulty=state["current_difficulty"],
        answer=state["current_answer"],
        evaluation=evaluation,
    )

    return {
        "evaluation_history": append_evaluation(
            state["evaluation_history"],
            record,
        ),
    }


# ---------------------------------------------------------
# CONTINUE / FINISH DECISION
# ---------------------------------------------------------

# Decide whether another question should be asked.
def should_continue(state: InterviewState):
    next_index = (
        state["current_question_index"] + 1
    )

    total_questions = (
        state["interview_config"]["total_questions"]
    )

    if next_index < total_questions:
        return "continue"

    return "finish"


# ---------------------------------------------------------
# NEXT QUESTION NODE
# ---------------------------------------------------------

# Move to the next question in the interview plan.
def next_question_node(state: InterviewState):
    return {
        "current_question_index": (
            state["current_question_index"] + 1
        ),
        "current_answer": "",
    }


# ---------------------------------------------------------
# FINAL RESULT NODE
# ---------------------------------------------------------

# Calculate the final interview result.
def final_result_node(state: InterviewState):
    records = state["evaluation_history"]

    scores = [
        record.evaluation.score
        for record in records
    ]

    overall_score = (
        sum(scores) / len(scores)
        if scores
        else 0
    )

    strengths = []
    weaknesses = []

    for record in records:
        strengths.extend(
            record.evaluation.strengths
        )
        weaknesses.extend(
            record.evaluation.weaknesses
        )

    if overall_score >= 8:
        recommendation = "Strong Hire"
    elif overall_score >= 6:
        recommendation = "Consider"
    else:
        recommendation = "Do Not Hire"

    return {
        "final_result": {
            "overall_score": round(
                overall_score,
                2,
            ),
            "strengths": strengths,
            "weaknesses": weaknesses,
            "recommendation": recommendation,
        },
        "interview_status": "completed",
    }


# ---------------------------------------------------------
# GRAPH
# ---------------------------------------------------------

builder = StateGraph(InterviewState)

builder.add_node("cv_node", cv_node)
builder.add_node("jd_node", jd_node)
builder.add_node(
    "question_planner",
    question_planner_node,
)
builder.add_node(
    "question_selector",
    question_selector_node,
)
builder.add_node(
    "answer_input",
    answer_input_node,
)
builder.add_node(
    "evaluation",
    evaluation_node,
)
builder.add_node(
    "next_question",
    next_question_node,
)
builder.add_node(
    "final_result",
    final_result_node,
)


# Start with CV processing.
builder.add_edge(
    START,
    "cv_node",
)

# CV → JD.
builder.add_edge(
    "cv_node",
    "jd_node",
)

# JD → interview planning.
builder.add_edge(
    "jd_node",
    "question_planner",
)

# Planner → first/current question.
builder.add_edge(
    "question_planner",
    "question_selector",
)

# Question → answer processing.
builder.add_edge(
    "question_selector",
    "answer_input",
)

# Answer → evaluation.
builder.add_edge(
    "answer_input",
    "evaluation",
)

# After evaluation, either continue or finish.
builder.add_conditional_edges(
    "evaluation",
    should_continue,
    {
        "continue": "next_question",
        "finish": "final_result",
    },
)

# Next question → question selector.
builder.add_edge(
    "next_question",
    "question_selector",
)

# Final result → END.
builder.add_edge(
    "final_result",
    END,
)


# ---------------------------------------------------------
# CHECKPOINT / PAUSE
# ---------------------------------------------------------

# MemorySaver stores interview state during local development.
memory = MemorySaver()

# Pause after question_selector so the API can return
# the question before waiting for the candidate's answer.
graph = builder.compile(
    checkpointer=memory,
    interrupt_after=["question_selector"],
)
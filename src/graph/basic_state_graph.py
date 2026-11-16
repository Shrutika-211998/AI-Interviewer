"""
LangGraph workflow for the AI Interview System.

The graph controls the complete interview flow:

CV
→ JD
→ Interview Plan
→ Introduction
→ Technical Question
→ Candidate Answer
→ Evaluation
→ Follow-up or Next Question
→ Final Result
"""

import os
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.file_parser import extract_text_from_pdf
from src.graph.state import InterviewState
from src.agents import (
    AnswerEvaluation,
    EvaluationRecord,
    InterviewPlan,
    InterviewQuestion,
    cv_chain,
    jd_chain,
    question_planner_chain,
    evaluation_chain,
)


load_dotenv()

USE_MOCKS = os.getenv("USE_MOCKS", "true").lower() == "true"

MAX_FOLLOW_UPS = 2


# =========================================================
# SIMPLE LOGGING
# =========================================================

def log(message: str):
    """Print important graph events."""
    print(f"[GRAPH] {message}", flush=True)


# =========================================================
# CV
# =========================================================

def cv_node(state: InterviewState):
    """Read and analyze the candidate CV."""

    log("CV analysis started.")

    if USE_MOCKS:
        return {
            "cv_text": "Mock CV",
            "candidate_profile": {
                "name": "Test Candidate",
                "skills": [
                    "Python",
                    "RAG",
                    "LangGraph",
                    "LangChain",
                ],
                "experience": [
                    "3 years Python development"
                ],
                "projects": [
                    "AI document question answering project"
                ],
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

    log("CV analysis completed.")

    return {
        "cv_text": cv_text,
        "candidate_profile": profile.model_dump(),
    }


# =========================================================
# JD
# =========================================================

def jd_node(state: InterviewState):
    """Read and analyze the job description."""

    log("JD analysis started.")

    if USE_MOCKS:
        return {
            "jd_text": "Mock JD",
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
                    "Build AI applications",
                    "Develop LLM workflows",
                    "Build backend services",
                ],
                "experience": [
                    "3+ years experience"
                ],
            },
        }

    jd_text = extract_text_from_pdf(
        state["jd_file_path"]
    )

    requirements = jd_chain.invoke({
        "jd_text": jd_text
    })

    log("JD analysis completed.")

    return {
        "jd_text": jd_text,
        "jd_requirements": requirements.model_dump(),
    }


# =========================================================
# INTERVIEW PLAN
# =========================================================

def question_planner_node(state: InterviewState):
    """Create the complete interview question plan."""

    log("Interview planning started.")

    if USE_MOCKS:

        questions = [
            InterviewQuestion(
                topic="Python",
                difficulty="easy",
                question="Explain Python decorators.",
                reason="Tests Python fundamentals.",
                expected_answer=(
                    "A decorator wraps another function and "
                    "adds or changes its behavior."
                ),
                evaluation_criteria=[
                    "Explains decorators",
                    "Explains wrapping a function",
                    "Explains adding or changing behavior",
                ],
            ),

            InterviewQuestion(
                topic="RAG",
                difficulty="medium",
                question="Explain the retrieval step in a RAG system.",
                reason="Tests RAG knowledge.",
                expected_answer=(
                    "Retrieval searches a knowledge source for "
                    "relevant information and provides that context "
                    "to the LLM."
                ),
                evaluation_criteria=[
                    "Explains retrieval",
                    "Mentions relevant documents or knowledge",
                    "Explains retrieved context going to the LLM",
                ],
            ),

            InterviewQuestion(
                topic="LangGraph",
                difficulty="medium",
                question="How does LangGraph manage state between nodes?",
                reason="Tests LangGraph knowledge.",
                expected_answer=(
                    "LangGraph passes shared state between nodes. "
                    "Nodes can read and update that state."
                ),
                evaluation_criteria=[
                    "Explains shared state",
                    "Nodes can read state",
                    "Nodes can update state",
                ],
            ),

            InterviewQuestion(
                topic="LangChain",
                difficulty="medium",
                question="How does LangChain complement LangGraph?",
                reason="Tests LangChain knowledge.",
                expected_answer=(
                    "LangChain provides LLM components such as prompts, "
                    "models and chains, while LangGraph manages the "
                    "workflow and state."
                ),
                evaluation_criteria=[
                    "Explains LangChain",
                    "Mentions prompts or models or chains",
                    "Explains LangGraph workflow",
                ],
            ),

            InterviewQuestion(
                topic="System Design",
                difficulty="hard",
                question="How would you design a production RAG system?",
                reason="Tests system design knowledge.",
                expected_answer=(
                    "A production RAG system includes ingestion, "
                    "chunking, embeddings, retrieval, context "
                    "construction, LLM generation, monitoring and "
                    "scalability."
                ),
                evaluation_criteria=[
                    "Document ingestion",
                    "Chunking",
                    "Embeddings",
                    "Retrieval",
                    "LLM generation",
                    "Production concerns",
                ],
            ),
        ]

        plan = InterviewPlan(
            questions=questions[
                :state["interview_config"]["total_questions"]
            ]
        )

    else:

        plan = question_planner_chain.invoke({
            "candidate_profile": state["candidate_profile"],
            "jd_requirements": state["jd_requirements"],
            "interview_config": state["interview_config"],
        })

    log(
        f"Interview plan created: "
        f"{len(plan.questions)} questions."
    )

    return {
        "interview_plan": plan,
        "current_question_index": 0,
        "question_history": [],
        "evaluation_history": [],
        "max_follow_ups_per_question": MAX_FOLLOW_UPS,
        "interview_status": "in_progress",
    }


# =========================================================
# INTRODUCTION
# =========================================================

def introduction_node(state: InterviewState):
    """Start the interview with a short introduction."""

    question = (
        "Please introduce yourself and briefly "
        "walk me through your background and experience."
    )

    log("Asking introduction question.")

    return {
        "interview_stage": "introduction",
        "current_question_type": "introduction",
        "current_question_id": "introduction",
        "current_turn_id": str(uuid.uuid4()),
        "current_question": question,
        "current_topic": "Introduction",
        "current_difficulty": "",
        "current_answer": "",
        "current_follow_up_count": 0,
        "current_decision": "",
        "interview_status": "in_progress",
    }


# =========================================================
# QUESTION SELECTOR
# =========================================================

def question_selector_node(state: InterviewState):
    """Select the next technical question."""

    index = state["current_question_index"]
    plan = state["interview_plan"]

    question = plan.questions[index]

    log(
        f"Question {index + 1}: "
        f"{question.topic} | "
        f"{question.difficulty}"
    )

    return {
        "interview_stage": "technical",
        "current_question_type": "primary",
        "current_question_id": f"q-{index + 1}",
        "current_turn_id": str(uuid.uuid4()),
        "current_parent_question_id": "",
        "current_question": question.question,
        "current_topic": question.topic,
        "current_difficulty": question.difficulty,
        "current_answer": "",
        "current_expected_answer": question.expected_answer,
        "current_evaluation_criteria": question.evaluation_criteria,
        "current_follow_up_count": 0,
        "current_decision": "",
        "interview_status": "in_progress",
    }


# =========================================================
# ANSWER INPUT
# =========================================================

def answer_input_node(state: InterviewState):
    """Receive the candidate's answer."""

    answer = state["current_answer"].strip()

    if not answer:
        raise ValueError("Candidate answer cannot be empty.")

    log(
        f"Answer received | "
        f"question={state['current_question_id']} | "
        f"length={len(answer)}"
    )

    history = [
        *state["question_history"],
        {
            "question_id": state["current_question_id"],
            "question": state["current_question"],
            "topic": state["current_topic"],
            "difficulty": state["current_difficulty"],
            "answer": answer,
        },
    ]

    return {
        "current_answer": answer,
        "question_history": history,
    }


# =========================================================
# EVALUATION
# =========================================================

def evaluation_node(state: InterviewState):
    """Evaluate the candidate's technical answer."""

    log(
        f"Evaluating question "
        f"{state['current_question_id']}"
    )

    if USE_MOCKS:

        answer = state["current_answer"].lower()

        # Simple mock scoring for local testing.
        if answer in {
            "don't know",
            "i don't know",
            "no idea",
            "not sure",
        }:
            score = 1
        elif len(answer) < 30:
            score = 2
        elif len(answer) < 80:
            score = 5
        else:
            score = 7

        evaluation = AnswerEvaluation(
            score=score,
            correctness="Mock evaluation.",
            strengths=[
                "Candidate attempted the question."
            ] if score >= 5 else [],
            weaknesses=[
                "Answer needs more technical detail."
            ] if score < 8 else [],
            feedback=(
                "Provide more technical explanation and "
                "a practical example."
                if score < 8
                else "Good answer."
            ),
        )

    else:

        evaluation = evaluation_chain.invoke({
            "question": state["current_question"],
            "topic": state["current_topic"],
            "difficulty": state["current_difficulty"],
            "expected_answer": state["current_expected_answer"],
            "evaluation_criteria": state["current_evaluation_criteria"],
            "answer": state["current_answer"],
        })

    record = EvaluationRecord(
        question=state["current_question"],
        topic=state["current_topic"],
        difficulty=state["current_difficulty"],
        answer=state["current_answer"],
        evaluation=evaluation,
    )

    history = [
        *state["evaluation_history"],
        record,
    ]

    log(f"Score: {evaluation.score}/10")

    return {
        "current_evaluation": evaluation,
        "evaluation_history": history,
        "interview_stage": "evaluation",
    }


# =========================================================
# ROUTE AFTER EVALUATION
# =========================================================

def route_after_evaluation(state: InterviewState):
    """
    Decide what happens after evaluation.

    Low score → limited follow-up.
    Otherwise → next question.
    """

    evaluation = state["current_evaluation"]

    score = evaluation.score

    follow_up_count = state["current_follow_up_count"]

    if (
        score <= 5
        and follow_up_count < state["max_follow_ups_per_question"]
    ):
        log("Decision: ask follow-up.")
        return "follow_up"

    total = state["interview_config"]["total_questions"]
    current = state["current_question_index"]

    if current + 1 >= total:
        log("Decision: finish interview.")
        return "finish"

    log("Decision: move to next question.")
    return "next"


# =========================================================
# FOLLOW-UP
# =========================================================

def follow_up_node(state: InterviewState):
    """Ask a limited follow-up question."""

    count = state["current_follow_up_count"] + 1

    question = (
        "Can you explain that in a little more detail "
        "and give a practical example?"
    )

    log(
        f"Follow-up {count}/"
        f"{state['max_follow_ups_per_question']}"
    )

    return {
        "interview_stage": "follow_up",
        "current_question_type": "follow_up",
        "current_question_id": (
            f"{state['current_question_id']}-f{count}"
        ),
        "current_parent_question_id": (
            state["current_question_id"]
        ),
        "current_turn_id": str(uuid.uuid4()),
        "current_question": question,
        "current_answer": "",
        "current_follow_up_count": count,
    }


# =========================================================
# NEXT QUESTION
# =========================================================

def next_question_node(state: InterviewState):
    """Move to the next planned question."""

    return {
        "current_question_index": (
            state["current_question_index"] + 1
        ),
        "current_answer": "",
        "current_evaluation": None,
        "current_decision": "",
    }


# =========================================================
# FINAL RESULT
# =========================================================

def final_result_node(state: InterviewState):
    """Create the final interview result."""

    evaluations = state["evaluation_history"]

    if evaluations:
        scores = [
            evaluation.evaluation.score
            for evaluation in evaluations
        ]

        overall_score = round(
            sum(scores) / len(scores),
            2,
        )
    else:
        overall_score = 0.0

    if overall_score >= 8:
        recommendation = "Strong Hire"
    elif overall_score >= 6:
        recommendation = "Hire"
    elif overall_score >= 4:
        recommendation = "Consider"
    else:
        recommendation = "Do Not Hire"

    strengths = []
    weaknesses = []

    question_results = []

    for index, record in enumerate(
        evaluations,
        start=1,
    ):

        strengths.extend(
            record.evaluation.strengths
        )

        weaknesses.extend(
            record.evaluation.weaknesses
        )

        question_results.append({
            "question_number": index,
            "question": record.question,
            "topic": record.topic,
            "difficulty": record.difficulty,
            "answer": record.answer,
            "score": record.evaluation.score,
            "correctness": record.evaluation.correctness,
            "strengths": record.evaluation.strengths,
            "weaknesses": record.evaluation.weaknesses,
            "feedback": record.evaluation.feedback,
        })

    final_result = {
        "overall_score": overall_score,
        "technical_score": overall_score,
        "recommendation": recommendation,
        "confidence": (
            "high"
            if len(evaluations)
            == state["interview_config"]["total_questions"]
            else "moderate"
        ),
        "interview_status": "completed",
        "questions_answered": len(evaluations),
        "total_questions": (
            state["interview_config"]["total_questions"]
        ),
        "question_evaluations": question_results,
        "strengths": strengths,
        "weaknesses": weaknesses,
    }

    log(
        f"Interview completed | "
        f"score={overall_score} | "
        f"recommendation={recommendation}"
    )

    return {
        "final_result": final_result,
        "interview_status": "completed",
        "interview_stage": "completed",
    }


# =========================================================
# GRAPH
# =========================================================

builder = StateGraph(InterviewState)

builder.add_node("cv", cv_node)
builder.add_node("jd", jd_node)
builder.add_node("planner", question_planner_node)
builder.add_node("introduction", introduction_node)
builder.add_node("question", question_selector_node)
builder.add_node("answer", answer_input_node)
builder.add_node("evaluation", evaluation_node)
builder.add_node("follow_up", follow_up_node)
builder.add_node("next_question", next_question_node)
builder.add_node("final_result", final_result_node)


# CV → JD → Plan → Introduction
builder.add_edge(START, "cv")
builder.add_edge("cv", "jd")
builder.add_edge("jd", "planner")
builder.add_edge("planner", "introduction")


# Introduction → first technical question
builder.add_edge("introduction", "question")


# Technical question → candidate answer
builder.add_edge("question", "answer")


# Candidate answer → evaluation
builder.add_edge("answer", "evaluation")


# Evaluation decides the next step
builder.add_conditional_edges(
    "evaluation",
    route_after_evaluation,
    {
        "follow_up": "follow_up",
        "next": "next_question",
        "finish": "final_result",
    },
)


# Follow-up → candidate answer
builder.add_edge("follow_up", "answer")


# Next question → question selector
builder.add_edge("next_question", "question")


# Final result → END
builder.add_edge("final_result", END)


# =========================================================
# CHECKPOINT
# =========================================================

memory = MemorySaver()

graph = builder.compile(
    checkpointer=memory,
    interrupt_after=[
        "introduction",
        "question",
    ],
)

log("Interview graph initialized.")
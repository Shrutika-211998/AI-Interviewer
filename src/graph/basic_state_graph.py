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
import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.file_parser import extract_text_from_pdf
from src.graph.state import InterviewState
from src.graph.local_practice import local_interview_plan, named_skills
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

USE_LOCAL_PLANNING = USE_MOCKS or os.getenv("USE_LOCAL_PLANNING", "false").lower() == "true"
MAX_FOLLOW_UPS = 1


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

    if USE_LOCAL_PLANNING:
        if state.get("cv_text"):
            return {"candidate_profile": {"skills": named_skills(state["cv_text"])}}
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

    cv_text = state.get("cv_text") or extract_text_from_pdf(state["cv_file_path"])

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

    if USE_LOCAL_PLANNING:
        if state.get("jd_text"):
            return {"jd_requirements": {"required_skills": named_skills(state["jd_text"])}}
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

    jd_text = state.get("jd_text") or extract_text_from_pdf(state["jd_file_path"])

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

    if USE_LOCAL_PLANNING and (state["cv_text"] != "Mock CV" or state["jd_text"] != "Mock JD"):
        plan = local_interview_plan(
            state["candidate_profile"]["skills"],
            state["jd_requirements"]["required_skills"],
            state["interview_config"],
            cv_text=state.get("cv_text", ""),
            jd_text=state.get("jd_text", ""),
        )
    elif USE_LOCAL_PLANNING:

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
            "question_type": state["current_question_type"],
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

def candidate_passed(answer: str) -> bool:
    """Recognize standalone passes, including punctuation added by STT."""
    normalized = answer.casefold().replace("’", "'")
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", normalized)
    phrase = " ".join(words)
    for prefix in ("i'm sorry ", "i am sorry ", "sorry "):
        phrase = phrase.removeprefix(prefix)
    return phrase in {
        "i don't know", "i do not know", "don't know", "no idea",
        "i have no idea", "not sure", "i'm not sure", "i am not sure",
        "skip", "skip this question", "please skip", "please skip this question",
        "pass", "next question", "i don't know the answer",
    }


def evaluation_node(state: InterviewState):
    """Evaluate the candidate's technical answer."""

    log(
        f"Evaluating question "
        f"{state['current_question_id']}"
    )

    answer = state["current_answer"]
    if candidate_passed(answer):
        evaluation = AnswerEvaluation(
            score=0,
            correctness="Skipped",
            strengths=[],
            weaknesses=[],
            feedback="This question was skipped.",
        )
    elif USE_MOCKS:
        # Simple mock scoring for local testing.
        if len(answer) < 30:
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

    if evaluation.kpis is not None:
        if evaluation.kpis.confidence is not None:
            evaluation.kpis.relevance = min(evaluation.kpis.relevance, 1)
        evaluation.score = sum(evaluation.kpis.model_dump(exclude_none=True).values())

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
        not candidate_passed(state["current_answer"])
        and score <= (2 if USE_MOCKS else 5)
        and follow_up_count < min(state["max_follow_ups_per_question"], MAX_FOLLOW_UPS)
    ):
        log("Decision: ask follow-up.")
        return "follow_up"

    total = len(state["interview_plan"].questions)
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

    primary = state["interview_plan"].questions[state["current_question_index"]]
    parent_id = f"q-{state['current_question_index'] + 1}"

    # Probe for new evidence without repeating the primary question.
    question = f"Can you give one practical example related to {primary.topic}?"

    log(
        f"Follow-up {count}/"
        f"{state['max_follow_ups_per_question']}"
    )

    return {
        "interview_stage": "follow_up",
        "current_question_type": "follow_up",
        "current_question_id": f"{parent_id}-f{count}",
        "current_parent_question_id": parent_id,
        "current_turn_id": str(uuid.uuid4()),
        "current_question": question,
        "current_answer": "",
        "current_follow_up_count": count,
    }


# =========================================================
# NEXT QUESTION
# =========================================================

def next_question_node(state: InterviewState):
    """Choose the next question from the unused part of the plan."""

    index = state["current_question_index"] + 1
    questions = list(state["interview_plan"].questions)
    score = state["current_evaluation"].score

    # Adapt the order while preserving the original topic and difficulty quotas.
    difficulty = {"easy": 0, "medium": 1, "hard": 2}
    current_level = difficulty.get(state["current_difficulty"], 1)
    candidates = range(index, len(questions))
    if score <= 5:
        easier = [
            i for i in candidates
            if difficulty.get(questions[i].difficulty, 1) < current_level
        ]
        selected = next(
            (i for i in easier if questions[i].topic == state["current_topic"]),
            easier[0] if easier else index,
        )
    elif score >= 8:
        harder = [
            i for i in candidates
            if difficulty.get(questions[i].difficulty, 1) > current_level
        ]
        selected = next(
            (i for i in harder if questions[i].topic != state["current_topic"]),
            harder[0] if harder else index,
        )
    else:
        selected = index

    questions[index], questions[selected] = questions[selected], questions[index]
    return {
        "interview_plan": InterviewPlan(questions=questions),
        "current_question_index": index,
        "current_answer": "",
        "current_evaluation": None,
        "current_decision": "",
    }


# =========================================================
# FINAL RESULT
# =========================================================

def final_result_node(state: InterviewState):
    """Build coaching feedback from evaluated turns and the planned questions."""
    history = state.get("question_history", [])
    plan = state.get("interview_plan")
    planned = plan.questions if plan else []
    total = len(planned) or state["interview_config"]["total_questions"]
    question_results = []
    scores_by_question = {}
    kpis_by_question = {}
    primary_by_id = {}

    for index, record in enumerate(state["evaluation_history"], start=1):
        turn = history[index - 1] if index <= len(history) else {}
        question_id = turn.get("question_id", f"q-{index}")
        primary_id = question_id.split("-f", 1)[0]
        question_type = turn.get("question_type", "primary")
        skipped = candidate_passed(record.answer)
        item = {
            "question_number": index,
            "question_type": question_type,
            "skipped": skipped,
            "question": record.question,
            "topic": record.topic,
            "difficulty": record.difficulty,
            "answer": record.answer,
            "score": record.evaluation.score,
            "kpis": record.evaluation.kpis.model_dump(exclude_none=True) if record.evaluation.kpis else None,
            "correctness": record.evaluation.correctness,
            "strengths": record.evaluation.strengths,
            "weaknesses": record.evaluation.weaknesses,
            "feedback": record.evaluation.feedback,
        }
        quote = " ".join(record.evaluation.evidence_quote.split())
        if quote and quote.casefold() in " ".join(record.answer.split()).casefold():
            item["evidence_quote"] = quote
        item["next_attempt"] = record.evaluation.next_attempt
        question_results.append(item)
        if question_type == "primary":
            primary_by_id[primary_id] = item
        if not skipped and item["score"] > scores_by_question.get(primary_id, -1):
            # A follow-up can add evidence without counting as another main question.
            scores_by_question[primary_id] = item["score"]
            kpis_by_question[primary_id] = item["kpis"]

    topic_groups = {}
    practice_candidates = []
    for index in range(total):
        question_id = f"q-{index + 1}"
        item = primary_by_id.get(question_id)
        reference = planned[index] if index < len(planned) else None
        if not reference and not item:
            continue

        topic = reference.topic if reference else item["topic"]
        score = scores_by_question.get(question_id)
        topic_groups.setdefault(topic, []).append((score, item))
        prompt = reference.question if reference else item["question"]
        if item and reference:
            item["example_answer"] = reference.expected_answer
            item["checklist"] = reference.evaluation_criteria

        if item is None:
            priority = 2
            reason = "This planned question was not reached."
        elif item["skipped"]:
            priority = 0
            reason = "Review the core concept, then try this question again."
        elif score <= 5:
            priority = 1
            reason = "Build a clearer answer with a concrete example."
        else:
            priority = 3
            reason = "Practice explaining your reasoning concisely."
        practice_candidates.append((priority, score or 0, {
            "topic": topic,
            "question": prompt,
            "reason": reason,
            "example_answer": reference.expected_answer if reference else "",
            "checklist": reference.evaluation_criteria if reference else [],
        }))

    topic_feedback = []
    for topic, entries in topic_groups.items():
        scores = [score for score, _ in entries if score is not None]
        average = sum(scores) / len(scores) if scores else None
        if average is None:
            status = "Revise this topic" if any(item for _, item in entries) else "Not assessed"
            evidence = "No complete answer was available to evaluate."
        else:
            status = "Keep practicing" if average < 6 else "Good foundation"
            evidence = next(
                (item["feedback"] for _, item in entries if item and not item["skipped"]),
                "Your answer was evaluated against the question criteria.",
            )
        topic_feedback.append({"topic": topic, "status": status, "evidence": evidence})

    # Show a short list across distinct topics, with skipped questions first.
    practice_plan = []
    seen_topics = set()
    for _, _, candidate in sorted(practice_candidates, key=lambda entry: entry[:2]):
        if candidate["topic"] not in seen_topics:
            seen_topics.add(candidate["topic"])
            practice_plan.append(candidate)
        if len(practice_plan) == 3:
            break

    primary_skipped = sum(item["skipped"] for item in primary_by_id.values())
    scores = [scores_by_question.get(question_id, 0) for question_id in primary_by_id]
    overall_score = round(sum(scores) / len(scores), 2) if scores else None
    used_kpis = [kpis_by_question.get(question_id) for question_id in primary_by_id]
    kpi_totals = None
    scored_kpis = [item for item in used_kpis if item is not None]
    rubric_versions = {"confidence" in item for item in scored_kpis}
    if len(rubric_versions) == 1 and all(
        item is not None or primary["skipped"]
        for item, primary in zip(used_kpis, primary_by_id.values())
    ):
        kpi_totals = {
            name: round(sum((item or {}).get(name, 0) for item in used_kpis) / len(used_kpis), 2)
            for name in scored_kpis[0]
        }

    score_reasons = []
    if USE_MOCKS:
        score_reasons.append("Sample scoring uses answer length. It cannot assess technical accuracy.")
    else:
        score_reasons.extend(dict.fromkeys(
            f"{item['topic']}: {point}"
            for item in question_results
            for point in item["strengths"]
        ))
        evidence = next((item for item in question_results if item.get("evidence_quote")), None)
        if evidence:
            score_reasons.insert(0, f"{evidence['topic']} evidence: “{evidence['evidence_quote']}”")
        missing_point = next((f"{item['topic']}: {item['weaknesses'][0]}"
                              for item in sorted(question_results, key=lambda item: item["score"])
                              if item["weaknesses"]), None)
        if missing_point:
            score_reasons = [*score_reasons[:1], missing_point, *score_reasons[1:]]
        if not score_reasons and scores:
            score_reasons.append("The answers showed limited evidence against the question criteria.")
    if primary_skipped:
        score_reasons.insert(0, f"{primary_skipped} primary question(s) were skipped and scored zero.")
    if not scores:
        score_reasons.insert(0, "No primary questions were evaluated.")

    improvement_steps = list(dict.fromkeys(
        f"{item['topic']}: {item['next_attempt'] or item['feedback']}"
        for item in sorted(question_results, key=lambda item: item["score"])
        if not item["skipped"] and (item["weaknesses"] or item["next_attempt"]) and not USE_MOCKS
    ))
    if not improvement_steps:
        improvement_steps = [f"{item['topic']}: Practice answering “{item['question']}” aloud."
                             for item in practice_plan]
    final_result = {
        "overall_score": overall_score,
        "score_reasons": score_reasons[:3],
        "kpi_scores": kpi_totals,
        "improvement_steps": improvement_steps[:3],
        "score_basis": "Average of the primary questions reached. Skipped questions count as zero.",
        "technical_score": overall_score,
        "interview_status": "completed",
        "questions_answered": len(primary_by_id) - primary_skipped,
        "questions_skipped": primary_skipped,
        "questions_not_reached": total - len(primary_by_id),
        "evaluation_mode": "mock" if USE_MOCKS else "gemini",
        "total_questions": total,
        "question_evaluations": question_results,
        "topic_feedback": topic_feedback,
        "practice_plan": practice_plan,
        "strengths": list(dict.fromkeys(
            point for item in question_results for point in item["strengths"]
        )),
        "weaknesses": list(dict.fromkeys(
            point for item in question_results for point in item["weaknesses"]
        )),
    }
    log(f"Interview completed | evaluated primary questions={len(scores)}")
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

def compile_interview_graph(checkpointer):
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_after=["introduction", "question", "follow_up"],
    )


@contextmanager
def open_interview_graph(checkpoint_path: Path):
    """Keep the SQLite connection open for the life of the backend."""
    import sqlite3
    from contextlib import closing

    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.checkpoint.sqlite import SqliteSaver

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    # Only restore the model types that the interview graph stores.
    serializer = JsonPlusSerializer(allowed_msgpack_modules=[
        ("src.agents", "InterviewPlan"),
        ("src.agents", "InterviewQuestion"),
        ("src.agents", "EvaluationRecord"),
        ("src.agents", "AnswerEvaluation"),
    ])
    with closing(sqlite3.connect(checkpoint_path, check_same_thread=False)) as conn:
        yield compile_interview_graph(SqliteSaver(conn, serde=serializer))


graph = compile_interview_graph(MemorySaver())

log("Interview graph initialized.")
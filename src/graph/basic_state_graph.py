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
# DEBUG LOGGING
# ---------------------------------------------------------

# Simple helper used throughout the graph to make debugging
# easier when following the interview execution in the terminal.
def log(message: str):
    print(f"[GRAPH DEBUG] {message}", flush=True)


# ---------------------------------------------------------
# CV NODE
# ---------------------------------------------------------

# Extract and analyze the candidate's CV.
def cv_node(state: InterviewState):
    log("CV node started.")

    if USE_MOCKS:
        log("Using mock CV analysis.")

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

    log("Real CV analysis completed.")

    return {
        "cv_text": cv_text,
        "candidate_profile": profile.model_dump(),
    }


# ---------------------------------------------------------
# JD NODE
# ---------------------------------------------------------

# Extract and analyze the job description.
def jd_node(state: InterviewState):
    log("JD node started.")

    if USE_MOCKS:
        log("Using mock JD analysis.")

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

    log("Real JD analysis completed.")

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

    log(
        f"Validating interview plan: "
        f"{len(questions)} questions."
    )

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

    log(
        f"Interview plan validated successfully: "
        f"{difficulty_counts}"
    )

    return plan


# ---------------------------------------------------------
# QUESTION PLANNER NODE
# ---------------------------------------------------------

# Generate the complete interview plan.
def question_planner_node(state: InterviewState):
    log("Question planner node started.")

    if USE_MOCKS:
        # Mock questions used only for local testing.
                # Mock questions used only for local testing.
        #
        # Each question now includes a hidden reference answer and
        # evaluation criteria. These are later used by the evaluator
        # to judge the candidate's answer realistically.
        mock_questions = [
            InterviewQuestion(
                topic="Python",
                difficulty="easy",
                question="Explain Python decorators.",
                reason="Tests Python fundamentals.",
                expected_answer=(
                    "A decorator is a callable that takes another "
                    "function or callable and extends or modifies "
                    "its behavior without changing the original "
                    "function's source code."
                ),
                evaluation_criteria=[
                    "Explains that a decorator wraps or accepts another callable",
                    "Explains that it extends or modifies behavior",
                    "Understands that the original function does not need to be changed",
                ],
            ),

            InterviewQuestion(
                topic="RAG",
                difficulty="medium",
                question="Explain the retrieval step in a RAG system.",
                reason="Tests RAG knowledge.",
                expected_answer=(
                    "The retrieval step searches a knowledge source, "
                    "often using vector or semantic search, to find "
                    "information relevant to the user's query. The "
                    "retrieved context is then provided to the language "
                    "model so it can generate a more grounded response."
                ),
                evaluation_criteria=[
                    "Explains what retrieval means in RAG",
                    "Mentions searching a knowledge source or relevant documents",
                    "Explains that relevant context is retrieved",
                    "Explains that retrieved context is provided to the LLM",
                    "Understands that retrieval helps ground the generated answer",
                ],
            ),

            InterviewQuestion(
                topic="LangGraph",
                difficulty="medium",
                question="How does LangGraph manage state between nodes?",
                reason="Tests LangGraph workflow knowledge.",
                expected_answer=(
                    "LangGraph maintains shared graph state that is "
                    "passed between nodes. Each node reads the relevant "
                    "state and can return updates, allowing later nodes "
                    "to use the updated information."
                ),
                evaluation_criteria=[
                    "Explains that LangGraph uses shared graph state",
                    "Explains that nodes can read state",
                    "Explains that nodes can update state",
                    "Understands that later nodes can use updated state",
                ],
            ),

            InterviewQuestion(
                topic="LangChain",
                difficulty="medium",
                question="How does LangChain complement LangGraph?",
                reason="Tests LangChain knowledge.",
                expected_answer=(
                    "LangChain provides components and abstractions for "
                    "building LLM applications, such as prompts, models, "
                    "structured output, and chains. LangGraph can use "
                    "these components inside a stateful graph workflow "
                    "to control multi-step application logic."
                ),
                evaluation_criteria=[
                    "Explains LangChain's role in LLM application development",
                    "Mentions components such as prompts, models, or chains",
                    "Explains that LangGraph manages workflow/state",
                    "Understands that LangChain components can be used inside LangGraph",
                ],
            ),

            InterviewQuestion(
                topic="System Design",
                difficulty="hard",
                question="How would you design a production RAG system?",
                reason="Tests advanced AI system design.",
                expected_answer=(
                    "A production RAG system should include document "
                    "ingestion and chunking, embedding generation, "
                    "a vector or hybrid retrieval layer, relevant "
                    "context construction, an LLM generation layer, "
                    "and production concerns such as evaluation, "
                    "monitoring, security, scalability, and latency."
                ),
                evaluation_criteria=[
                    "Covers document ingestion and chunking",
                    "Explains embedding generation",
                    "Includes vector or hybrid retrieval",
                    "Explains how retrieved context reaches the LLM",
                    "Considers evaluation or monitoring",
                    "Considers production concerns such as scalability, latency, or security",
                ],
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

    log("Question planner completed.")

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

    log(
        f"Selecting question {index + 1}: "
        f"topic={question.topic}, "
        f"difficulty={question.difficulty}"
    )

    return {
        # Candidate-facing question.
        "current_question": question.question,

        # Metadata used for interview tracking and reporting.
        "current_topic": question.topic,
        "current_difficulty": question.difficulty,

        # Hidden evaluation reference.
        # These values are stored in LangGraph state but are NOT
        # returned to the candidate by the interview API.
        "current_expected_answer": question.expected_answer,
        "current_evaluation_criteria": question.evaluation_criteria,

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

    log(
        f"Answer received for question "
        f"{state['current_question_index'] + 1}."
    )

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
    log(
        f"Evaluation started for question "
        f"{state['current_question_index'] + 1}."
    )
    if USE_MOCKS:
        # =========================================================
        # MOCK EVALUATOR
        # =========================================================
        # Even in mock mode, we want realistic score variation.
        #
        # The mock evaluator checks the candidate answer against
        # the hidden evaluation criteria stored in LangGraph state.
        #
        # This is NOT the final production evaluator.
        # It is only for testing the complete interview flow
        # without calling Gemini.
        
        answer = state["current_answer"].strip().lower()

        criteria = [
            criterion.lower()
            for criterion in state["current_evaluation_criteria"]
        ]

        # ---------------------------------------------------------
        # Handle empty / "don't know" type answers first.
        # ---------------------------------------------------------
        if not answer or answer in {
            "i don't know",
            "dont know",
            "don't know",
            "no idea",
            "not sure",
        }:
            score = 1
            correctness = "The candidate did not provide a meaningful technical answer."
            strengths = []
            weaknesses = [
                "Unable to explain the required concept",
                "No supporting technical details provided",
            ]
            feedback = (
                "The answer needs a clearer understanding of the core concept."
            )

        else:
            # -----------------------------------------------------
            # Check how many evaluation criteria are represented
            # in the candidate's answer.
            #
            # This is intentionally simple because this is only
            # mock mode. The real Gemini evaluator will perform
            # semantic evaluation.
            # -----------------------------------------------------
            matched_criteria = 0

            for criterion in criteria:
                # Extract important words from each criterion.
                words = [
                    word
                    for word in criterion.split()
                    if len(word) >= 5
                ]

                # Count criterion as matched when at least one
                # meaningful concept appears in the answer.
                if any(word in answer for word in words):
                    matched_criteria += 1

            total_criteria = len(criteria)

            if total_criteria == 0:
                score = 5
            else:
                coverage = matched_criteria / total_criteria

                if coverage >= 0.80:
                    score = 9
                elif coverage >= 0.60:
                    score = 7
                elif coverage >= 0.40:
                    score = 5
                elif coverage >= 0.20:
                    score = 3
                else:
                    score = 2

            # -----------------------------------------------------
            # Generate mock evaluation details.
            # -----------------------------------------------------
            if score >= 8:
                correctness = (
                    "The answer covers most of the expected technical concepts."
                )
                strengths = [
                    "Covers important expected concepts",
                    "Shows understanding of the topic",
                ]
                weaknesses = [
                    "Could provide a more detailed practical example",
                ]
                feedback = (
                    "Good technical answer. A stronger explanation with "
                    "more depth or a practical example would improve it."
                )

            elif score >= 5:
                correctness = (
                    "The answer is partially correct but misses some "
                    "important technical concepts."
                )
                strengths = [
                    "Shows partial understanding of the topic",
                ]
                weaknesses = [
                    "Several expected concepts are missing",
                    "Explanation could be more precise",
                ]
                feedback = (
                    "The core idea is partially understood, but the answer "
                    "needs more technical detail and coverage of the missing concepts."
                )

            else:
                correctness = (
                    "The answer does not adequately cover the expected "
                    "technical concepts."
                )
                strengths = []
                weaknesses = [
                    "Important technical concepts are missing",
                    "Answer needs greater technical accuracy",
                ]
                feedback = (
                    "Review the core concept and explain the important "
                    "technical points more clearly."
                )

        log(
            f"Mock evaluation completed | "
            f"score={score} | "
            f"criteria_matched={matched_criteria if answer else 0}/"
            f"{len(criteria)}"
        )

        evaluation = AnswerEvaluation(
            score=score,
            correctness=correctness,
            strengths=strengths,
            weaknesses=weaknesses,
            feedback=feedback,
        )
    else:
        evaluation = evaluation_chain.invoke(
    {
        # Candidate ला विचारलेला actual question.
        "question": state["current_question"],

        # Question चा topic.
        "topic": state["current_topic"],

        # Question ची difficulty.
        "difficulty": state["current_difficulty"],

        # Hidden reference answer.
        # Candidate ला हा answer कधीही दाखवायचा नाही.
        "expected_answer": state["current_expected_answer"],

        # Hidden concepts that the evaluator should check.
        "evaluation_criteria": state["current_evaluation_criteria"],

        # Candidate ने दिलेलं actual answer.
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

    log(
        f"Evaluation completed. "
        f"Score={evaluation.score}"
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
        log(
            f"Interview continues. "
            f"Next question index={next_index}"
        )
        return "continue"

    log("Interview question limit reached. Finishing interview.")

    return "finish"


# ---------------------------------------------------------
# NEXT QUESTION NODE
# ---------------------------------------------------------

# Move to the next question in the interview plan.
def next_question_node(state: InterviewState):
    next_index = (
        state["current_question_index"] + 1
    )

    log(
        f"Moving to next question. "
        f"Index={next_index}"
    )

    return {
        "current_question_index": next_index,
        "current_answer": "",
    }


# ---------------------------------------------------------
# UNIQUE LIST HELPER
# ---------------------------------------------------------

# Remove duplicate text while preserving the original order.
#
# Example:
# ["Clear explanation", "Relevant concepts",
#  "Clear explanation"]
#
# becomes:
# ["Clear explanation", "Relevant concepts"]
def unique_items(items):
    unique = []
    seen = set()

    for item in items:
        # Convert to string so the final result remains
        # safe even if an evaluation provider returns
        # a non-string value.
        item = str(item).strip()

        if not item:
            continue

        # Use lowercase comparison so that:
        # "Clear Explanation"
        # and
        # "clear explanation"
        # are treated as the same item.
        normalized = item.lower()

        if normalized not in seen:
            seen.add(normalized)
            unique.append(item)

    return unique


# ---------------------------------------------------------
# REPORT HELPERS
# ---------------------------------------------------------

def unique_items(items):
    """
    Remove duplicate text while preserving the original order.

    Why:
    Each question can produce the same strength/weakness. A report
    should show the insight once instead of repeating it five times.
    """
    unique = []
    seen = set()

    for item in items:
        item = str(item).strip()

        if not item:
            continue

        normalized = item.lower()

        if normalized not in seen:
            seen.add(normalized)
            unique.append(item)

    return unique


def average_score(values):
    """
    Safely calculate an average score.

    Why:
    Partial interviews can contain zero evaluations, so the report
    generator must never divide by zero.
    """
    numeric_values = [
        float(value)
        for value in values
        if value is not None
    ]

    if not numeric_values:
        return 0.0

    return sum(numeric_values) / len(numeric_values)


def build_topic_performance(records):
    """
    Aggregate evaluated answers by interview topic.

    Output example:
    {
        "Python": {
            "score": 8.5,
            "questions_answered": 1
        }
    }

    Why:
    The recruiter should be able to see which technical areas were
    strong or weak instead of seeing only one overall number.
    """
    grouped = {}

    for record in records:
        topic = str(record.topic).strip() or "Unspecified"
        score = float(record.evaluation.score)

        grouped.setdefault(topic, [])
        grouped[topic].append(score)

    result = {}

    for topic, scores in grouped.items():
        result[topic] = {
            "score": round(average_score(scores), 2),
            "questions_answered": len(scores),
        }

    return result


def build_difficulty_performance(records):
    """
    Aggregate scores by easy / medium / hard difficulty.

    Why:
    A strong performance on a hard question provides a different
    signal from a strong performance on an easy question.
    """
    grouped = {
        "easy": [],
        "medium": [],
        "hard": [],
    }

    for record in records:
        difficulty = str(record.difficulty).strip().lower()

        if difficulty in grouped:
            grouped[difficulty].append(
                float(record.evaluation.score)
            )

    result = {}

    for difficulty, scores in grouped.items():
        if scores:
            result[difficulty] = {
                "score": round(average_score(scores), 2),
                "questions_answered": len(scores),
            }
        else:
            result[difficulty] = {
                "score": None,
                "questions_answered": 0,
            }

    return result


def build_question_evaluations(records):
    """
    Convert EvaluationRecord objects into frontend-safe dictionaries.

    Why:
    Pydantic/model objects are useful inside LangGraph, but the report
    API should return a predictable JSON-friendly structure.
    """
    result = []

    for index, record in enumerate(records, start=1):
        evaluation = record.evaluation

        result.append({
            "question_number": index,
            "question": record.question,
            "topic": record.topic,
            "difficulty": record.difficulty,
            "answer": record.answer,
            "score": float(evaluation.score),
            "correctness": evaluation.correctness,
            "strengths": unique_items(evaluation.strengths),
            "weaknesses": unique_items(evaluation.weaknesses),
            "feedback": evaluation.feedback,
        })

    return result


def build_jd_alignment(state, topic_performance):
    """
    Build a conservative JD-alignment view from interview evidence.

    Important:
    This is NOT a fabricated LLM judgement.

    The current evaluation model gives us question/topic scores, while
    jd_requirements contains required/preferred skill names. We only
    attach a numeric interview score when a JD skill can be matched
    directly to an evaluated interview topic.

    Unassessed requirements remain "not_assessed" instead of pretending
    that the interview validated them.
    """
    requirements = state.get("jd_requirements") or {}

    required_skills = requirements.get("required_skills") or []
    preferred_skills = requirements.get("preferred_skills") or []

    # Case-insensitive topic lookup for direct evidence matching.
    topic_lookup = {
        str(topic).strip().lower(): details
        for topic, details in topic_performance.items()
    }

    def match_skills(skills):
        matched = []

        for skill in skills:
            skill_name = str(skill).strip()

            if not skill_name:
                continue

            details = topic_lookup.get(skill_name.lower())

            if details:
                score = details["score"]

                matched.append({
                    "skill": skill_name,
                    "score": score,
                    "status": (
                        "strong"
                        if score >= 8
                        else "good"
                        if score >= 6
                        else "needs_improvement"
                    ),
                })
            else:
                matched.append({
                    "skill": skill_name,
                    "score": None,
                    "status": "not_assessed",
                })

        return matched

    required = match_skills(required_skills)
    preferred = match_skills(preferred_skills)

    assessed_scores = [
        item["score"]
        for item in [*required, *preferred]
        if item["score"] is not None
    ]

    return {
        "required_skills": required,
        "preferred_skills": preferred,
        "assessed_average": (
            round(average_score(assessed_scores), 2)
            if assessed_scores
            else None
        ),
    }


def build_recommendation(
    overall_score,
    questions_answered,
    total_questions,
):
    """
    Generate a recommendation using both score and evidence volume.

    Why:
    A candidate who ends after one question should not receive a
    confident Strong Hire merely because that one answer was good.
    """
    completion_ratio = (
        questions_answered / total_questions
        if total_questions
        else 0
    )

    if questions_answered == 0:
        return "Insufficient Evidence", "low"

    # Less than half the planned interview does not provide enough
    # evidence for a strong hiring recommendation.
    if completion_ratio < 0.5:
        return "Insufficient Evidence", "low"

    if completion_ratio < 1:
        confidence = "moderate"
    else:
        confidence = "high"

    if overall_score >= 8:
        recommendation = "Strong Hire"
    elif overall_score >= 6:
        recommendation = "Hire"
    elif overall_score >= 4:
        recommendation = "Consider"
    else:
        recommendation = "Do Not Hire"

    return recommendation, confidence


# ---------------------------------------------------------
# FINAL RESULT NODE
# ---------------------------------------------------------

def final_result_node(state: InterviewState):
    """
    Build the complete interview report.

    The frontend does NOT calculate any score.

    This node is the single source of truth for:
    - overall technical score
    - topic performance
    - difficulty performance
    - JD evidence alignment
    - question-by-question evaluation
    - strengths / weaknesses
    - recommendation
    - confidence
    """
    log("Final result node started.")

    records = state["evaluation_history"]

    total_questions = state["interview_config"]["total_questions"]
    questions_answered = len(records)

    # -----------------------------------------------------
    # Overall / technical score
    # -----------------------------------------------------
    #
    # The current evaluator provides one 0-10 score per answer.
    # Until the evaluator exposes separate dimensions such as
    # correctness/depth/reasoning, the defensible technical score
    # is the average of those evaluated answer scores.

    scores = [
        float(record.evaluation.score)
        for record in records
    ]

    overall_score = round(
        average_score(scores),
        2,
    )

    technical_score = overall_score

    # -----------------------------------------------------
    # Strengths / weaknesses
    # -----------------------------------------------------

    strengths = []
    weaknesses = []

    for record in records:
        strengths.extend(
            record.evaluation.strengths
        )

        weaknesses.extend(
            record.evaluation.weaknesses
        )

    unique_strengths = unique_items(strengths)
    unique_weaknesses = unique_items(weaknesses)

    # -----------------------------------------------------
    # Topic + difficulty analysis
    # -----------------------------------------------------

    topic_performance = build_topic_performance(records)
    difficulty_performance = build_difficulty_performance(records)

    # -----------------------------------------------------
    # Question-level report
    # -----------------------------------------------------

    question_evaluations = build_question_evaluations(records)

    # -----------------------------------------------------
    # JD alignment
    # -----------------------------------------------------

    jd_alignment = build_jd_alignment(
        state,
        topic_performance,
    )

    # -----------------------------------------------------
    # Recommendation + confidence
    # -----------------------------------------------------

    recommendation, confidence = build_recommendation(
        overall_score=overall_score,
        questions_answered=questions_answered,
        total_questions=total_questions,
    )

    # -----------------------------------------------------
    # Final assessment text
    # -----------------------------------------------------
    #
    # This remains evidence-based and deliberately concise. We do not
    # invent qualitative claims that the current evaluator does not
    # provide.

    if not records:
        final_assessment = (
            "The interview ended before any answer could be evaluated."
        )
    elif confidence == "low":
        final_assessment = (
            "The interview ended early and did not provide enough "
            "evidence for a reliable overall assessment."
        )
    elif unique_weaknesses:
        final_assessment = (
            "The candidate demonstrated relevant technical knowledge, "
            "with the main improvement areas identified in the "
            "question-level evaluations."
        )
    else:
        final_assessment = (
            "The candidate demonstrated consistent technical "
            "performance across the evaluated interview questions."
        )

    final_result = {
        # Core summary
        "overall_score": overall_score,
        "technical_score": technical_score,
        "recommendation": recommendation,
        "confidence": confidence,

        # Interview evidence volume
        "interview_status": "completed",
        "questions_answered": questions_answered,
        "total_questions": total_questions,

        # Analysis
        "jd_alignment": jd_alignment,
        "topic_performance": topic_performance,
        "difficulty_performance": difficulty_performance,

        # Traceable evidence
        "question_evaluations": question_evaluations,

        # Executive summary
        "strengths": unique_strengths,
        "weaknesses": unique_weaknesses,
        "final_assessment": final_assessment,
    }

    # -----------------------------------------------------
    # Debug logs
    # -----------------------------------------------------

    log(
        f"Questions answered: "
        f"{questions_answered}/{total_questions}"
    )

    log(
        f"Final score calculated: "
        f"{overall_score}"
    )

    log(
        f"Technical score: "
        f"{technical_score}"
    )

    log(
        f"Unique strengths: "
        f"{len(unique_strengths)}"
    )

    log(
        f"Unique weaknesses: "
        f"{len(unique_weaknesses)}"
    )

    log(
        f"Topic performance: "
        f"{topic_performance}"
    )

    log(
        f"Difficulty performance: "
        f"{difficulty_performance}"
    )

    log(
        f"JD assessed average: "
        f"{jd_alignment['assessed_average']}"
    )

    log(
        f"Recommendation: "
        f"{recommendation}"
    )

    log(
        f"Assessment confidence: "
        f"{confidence}"
    )

    log("Final result node completed.")

    return {
        "final_result": final_result,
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

log("LangGraph interview graph initialized successfully.")
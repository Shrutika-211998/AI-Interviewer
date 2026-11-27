import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field

import requests
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


# =========================================================
# ENVIRONMENT
# =========================================================

# Load environment variables such as GOOGLE_API_KEY.
load_dotenv()


# =========================================================
# CV ANALYSIS MODEL
# =========================================================

# Structured output produced by the CV analysis agent.
class CandidateProfile(BaseModel):
    name: str = Field(
        description="Candidate's full name"
    )

    skills: list[str] = Field(
        description="Technical and professional skills explicitly mentioned in the CV"
    )

    experience: list[str] = Field(
        description="Work experience explicitly mentioned in the CV"
    )

    projects: list[str] = Field(
        description="Projects explicitly mentioned in the CV"
    )

    education: list[str] = Field(
        description="Education qualifications explicitly mentioned in the CV"
    )


# =========================================================
# JOB DESCRIPTION ANALYSIS MODEL
# =========================================================

# Structured output produced by the JD analysis agent.
class JobDescription(BaseModel):
    required_skills: list[str] = Field(
        description="Skills explicitly required by the job description"
    )

    preferred_skills: list[str] = Field(
        description="Preferred or nice-to-have skills explicitly mentioned"
    )

    responsibilities: list[str] = Field(
        description="Main responsibilities mentioned in the job description"
    )

    experience: list[str] = Field(
        description="Experience requirements explicitly mentioned"
    )


# =========================================================
# INTERVIEW QUESTION MODEL
# =========================================================

# Each planned question now contains not only the question itself,
# but also the hidden evaluation reference that will later be used
# to judge the candidate's answer.
#
# IMPORTANT:
# expected_answer and evaluation_criteria are backend-only data.
# They should NOT be shown to the candidate.
class InterviewQuestion(BaseModel):
    topic: str = Field(
        description="Technical topic being assessed"
    )

    difficulty: str = Field(
        description="Question difficulty: easy, medium, or hard"
    )

    question: str = Field(
        description="The interview question shown to the candidate"
    )

    reason: str = Field(
        description="Why this question is relevant to the candidate and JD"
    )

    expected_answer: str = Field(
        description=(
            "Reference answer describing the technically correct "
            "answer expected from a strong candidate"
        )
    )

    evaluation_criteria: list[str] = Field(
        description=(
            "Specific concepts or points that should be considered "
            "when evaluating the candidate's answer"
        )
    )


# =========================================================
# ANSWER EVALUATION MODEL
# =========================================================

# Structured output produced by the answer evaluator.
class AnswerKpis(BaseModel):
    correctness: int = Field(ge=0, le=4)
    criteria_coverage: int = Field(ge=0, le=3)
    # Older checkpoints used two relevance points and had no confidence KPI.
    relevance: int = Field(ge=0, le=2)
    explanation: int = Field(ge=0, le=1)
    confidence: int | None = Field(default=None, ge=0, le=1)


class AnswerEvaluation(BaseModel):
    score: int = Field(
        ge=0,
        le=10,
        description="Overall technical answer score from 0 to 10"
    )

    kpis: AnswerKpis | None = None
    evidence_quote: str = Field(default="", description="Short verbatim excerpt of the answer supporting the evaluation")
    next_attempt: str = Field(default="", description="One concrete change to make in the next attempt")

    correctness: str = Field(
        description=(
            "Assessment of whether the candidate's answer is "
            "technically correct, partially correct, or incorrect"
        )
    )

    strengths: list[str] = Field(
        description="Strong technical points demonstrated in the answer"
    )

    weaknesses: list[str] = Field(
        description="Missing, incorrect, unclear, or weak technical points"
    )

    feedback: str = Field(
        description="Concise constructive feedback for the candidate"
    )


# =========================================================
# EVALUATION RECORD
# =========================================================

# Stores the complete evidence for one evaluated interview answer.
#
# Keeping the original question + answer + evaluation together makes
# the final report traceable and auditable.
class EvaluationRecord(BaseModel):
    question: str
    topic: str
    difficulty: str
    answer: str
    evaluation: AnswerEvaluation


# =========================================================
# INTERVIEW PLAN MODEL
# =========================================================

# Complete ordered interview plan generated by the question planner.
class InterviewPlan(BaseModel):
    questions: list[InterviewQuestion] = Field(
        description="Ordered list of interview questions"
    )


# =========================================================
# GEMINI LLM
# =========================================================

# Gemini is used for CV analysis, JD analysis, question planning,
# and answer evaluation.
#
# The API key is loaded from the environment by load_dotenv().
def structured_gemini(schema):
    def evaluate(prompt):
        key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Configure GOOGLE_API_KEY for live evaluation.")

        model = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
        messages = prompt.to_messages()
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={
                "systemInstruction": {"parts": [{"text": messages[0].content}]},
                "contents": [{"role": "user", "parts": [{"text": messages[-1].content}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": schema.model_json_schema(),
                },
            },
            timeout=25,
        )
        response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        return schema.model_validate_json("".join(part["text"] for part in parts if "text" in part))

    return RunnableLambda(evaluate)


# =========================================================
# CV ANALYST
# =========================================================

cv_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a CV Analyst.

Analyze the candidate CV and extract only information explicitly
present in the CV.

Rules:
- Do not invent information.
- Do not infer skills that are not explicitly supported.
- Do not exaggerate experience.
- Keep the extracted information concise.

Return:
- candidate name
- technical and professional skills
- work experience
- projects
- education
""",
        ),
        (
            "human",
            "Candidate CV:\n\n{cv_text}",
        ),
    ]
)


# Convert Gemini output into the CandidateProfile Pydantic model.
cv_chain = (
    cv_prompt
    | structured_gemini(CandidateProfile)
)


# =========================================================
# JOB DESCRIPTION ANALYST
# =========================================================

jd_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Job Description Analyst.

Analyze the job description and extract only information explicitly
present in the job description.

Rules:
- Do not invent requirements.
- Do not infer requirements that are not stated.
- Separate required skills from preferred skills.
- Keep the extracted information concise.

Return structured information about:
- required skills
- preferred skills
- responsibilities
- experience requirements
""",
        ),
        (
            "human",
            "Job Description:\n\n{jd_text}",
        ),
    ]
)


# Convert Gemini output into the JobDescription Pydantic model.
jd_chain = (
    jd_prompt
    | structured_gemini(JobDescription)
)


# =========================================================
# QUESTION PLANNER
# =========================================================

question_planner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert technical Interview Question Planner.

Create a structured interview plan based strictly on:

1. The candidate's CV profile.
2. The job description requirements.
3. The interview configuration.

=========================================================
INTERVIEW PLANNING RULES
=========================================================

- Generate exactly the number of questions specified by
  total_questions.

- Follow the specified difficulty distribution exactly.

- Respect minimum_questions_per_topic.

- Prioritize skills that are both:
  - relevant to the job description
  - supported by the candidate's CV.

- Identify important JD requirements that are missing or weak
  in the candidate's CV.

- Include questions that verify missing or weak required skills
  where appropriate.

- Questions must be relevant to the target technical role.

- When the CV lists a project that supports a JD responsibility, cite that project
  and ask how the candidate would apply or adapt their approach to that responsibility.
  Ask what they personally did and how they verified the result.

- Do not invent candidate experience.

- Do not assume the candidate has a skill simply because it appears
  in the JD.

- Questions should progress from easier to harder where appropriate.

=========================================================
EXPECTED ANSWER GENERATION
=========================================================

For EVERY question, also generate:

1. expected_answer

This must describe what a technically strong answer should contain.

2. evaluation_criteria

This must contain a concise list of specific technical concepts,
facts, reasoning steps, or practical points that an evaluator
should look for.

The evaluation criteria should be specific to the question.

Do NOT create generic criteria such as:
- "Answer should be good"
- "Candidate should explain clearly"

Instead use criteria such as:
- "Explains that RAG retrieves relevant external information"
- "Explains that retrieved context is provided to the LLM"
- "Explains why grounding can reduce unsupported answers"

=========================================================
IMPORTANT
=========================================================

expected_answer and evaluation_criteria are internal evaluation
references.

They will NOT be shown to the candidate.

They exist so that the answer evaluator can compare the candidate's
response against a consistent technical reference.

Do not require the candidate to use the exact wording of
expected_answer.

Equivalent technically correct explanations must receive credit.

Return only the structured interview plan.
""",
        ),
        (
            "human",
            """
Candidate Profile:
{candidate_profile}

Job Description:
{jd_requirements}

Interview Configuration:
{interview_config}
""",
        ),
    ]
)


# Generate the complete structured interview plan.
question_planner_chain = (
    question_planner_prompt
    | structured_gemini(InterviewPlan)
)


# =========================================================
# ANSWER EVALUATOR
# =========================================================

evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert technical interviewer evaluating a candidate's
answer.

Your evaluation must be evidence-based.

The candidate's answer MUST be evaluated against:
- the interview question
- the topic
- the difficulty
- the expected answer
- the evaluation criteria

=========================================================
EVALUATION PRINCIPLES
=========================================================

1. TECHNICAL CORRECTNESS

Determine whether the candidate's statements are technically correct.

Incorrect technical claims must reduce the score.

2. CONCEPTUAL UNDERSTANDING

Check whether the candidate demonstrates understanding of the
underlying concept rather than merely repeating keywords.

3. RELEVANCE

The answer must address the actual interview question.

An unrelated answer should receive a low score even if the answer
contains technically correct information.

4. DEPTH

Consider how completely the candidate explains the required concept.

A short but correct answer can receive reasonable credit, but an
answer missing important concepts should not receive a high score.

5. EVALUATION CRITERIA

Use the supplied evaluation criteria as the main checklist.

Do NOT require every criterion if the candidate gives an equivalent
technically correct explanation.

6. EXPECTED ANSWER

Use expected_answer as a reference, NOT as an exact string to match.

Equivalent wording and alternative technically valid explanations
must receive credit.

7. DO NOT INVENT

Only evaluate evidence present in the candidate's answer.

Do not assume that the candidate knows something they did not
demonstrate.

=========================================================
SCORE GUIDELINES
=========================================================

0-1:
- No meaningful answer
- "Don't know"
- Completely irrelevant response
- Fundamentally incorrect response

2-3:
- Very limited understanding
- Major technical errors
- Only a small relevant point

4-5:
- Partial understanding
- Some correct concepts
- Important gaps or inaccuracies

6-7:
- Mostly correct
- Good understanding
- Some missing depth or minor inaccuracies

8-9:
- Strong technically correct answer
- Covers most important evaluation criteria
- Demonstrates good understanding and useful detail

10:
- Excellent answer
- Technically correct and comprehensive
- Covers the important evaluation criteria
- Demonstrates strong reasoning/depth where appropriate

IMPORTANT:

Do NOT give a high score simply because the candidate used
technical keywords.

Do NOT give 8/10 by default.

Very short, irrelevant, or "Don't know" answers must receive
appropriately low scores.

Be fair about wording and grammar.

Score the answer using these four KPIs and always fill the kpis object:
- correctness: 0–4 for accurate technical claims
- criteria_coverage: 0–3 for the important evaluation criteria addressed
- relevance: 0–1 for directly answering the question
- explanation: 0–1 for a clear reasoning step or a useful example
- confidence: 0–1 for giving a clear, direct answer and expressing uncertainty
  appropriately. Assess how the candidate phrases the answer. Do not infer their
  feelings from the transcript or penalize pauses, fillers, accent, or speech rate.
The overall score is the sum. Explain the score using observed strengths and
missing points, including delivery when it affected the confidence point.
For evidence_quote, copy a short contiguous excerpt from the candidate answer
verbatim. Leave it empty when there is no useful excerpt. For next_attempt,
suggest one technically specific action the candidate can practice next.
Return only the structured evaluation.
""",
        ),
        (
            "human",
            """
Interview Question:
{question}

Topic:
{topic}

Difficulty:
{difficulty}

Expected Answer:
{expected_answer}

Evaluation Criteria:
{evaluation_criteria}

Candidate Answer:
{answer}
""",
        ),
    ]
)


# Generate a structured AnswerEvaluation object.
evaluation_chain = (
    evaluation_prompt
    | structured_gemini(AnswerEvaluation)
)
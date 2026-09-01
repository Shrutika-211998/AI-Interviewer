from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


# Define the structured output for CV analysis.
class CandidateProfile(BaseModel):
    name: str = Field(
        description="Candidate's full name"
    )
    skills: list[str] = Field(
        description="Technical and professional skills"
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


# Define the structured output for JD analysis.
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


# Define the structure of each planned interview question.
class InterviewQuestion(BaseModel):
    topic: str = Field(
        description="Technical topic being assessed"
    )
    difficulty: str = Field(
        description="Question difficulty: easy, medium, or hard"
    )
    question: str = Field(
        description="The interview question"
    )
    reason: str = Field(
        description="Why this question is relevant to the candidate and JD"
    )


# Define the structured output for evaluating a candidate's answer.
class AnswerEvaluation(BaseModel):
    score: int = Field(
        description="Score from 0 to 10"
    )
    correctness: str = Field(
        description="How technically correct the answer is"
    )
    strengths: list[str] = Field(
        description="Strong points in the candidate's answer"
    )
    weaknesses: list[str] = Field(
        description="Missing or incorrect points"
    )
    feedback: str = Field(
        description="Concise constructive feedback"
    )

# Store the complete context of an evaluated interview answer.
class EvaluationRecord(BaseModel):
    question: str
    topic: str
    difficulty: str
    answer: str
    evaluation: AnswerEvaluation

# Define the complete interview plan.
class InterviewPlan(BaseModel):
    questions: list[InterviewQuestion] = Field(
        description="Ordered list of interview questions"
    )


# Initialize the Gemini LLM used by all interview agents.
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
)


# -------------------------
# CV ANALYST
# -------------------------

cv_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a CV Analyst.

Analyze the candidate CV and extract only information explicitly
present in the CV.

Do not invent or assume information.

Return:
- candidate name
- technical skills
- work experience
- projects
- education

Keep the output structured and concise.""",
        ),
        (
            "human",
            "Candidate CV:\n\n{cv_text}",
        ),
    ]
)


cv_chain = (
    cv_prompt
    | llm.with_structured_output(CandidateProfile)
)


# -------------------------
# JOB DESCRIPTION ANALYST
# -------------------------

jd_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a Job Description Analyst.

Analyze the job description and extract only information explicitly
present in the job description.

Do not invent or assume requirements.

Return structured information about:
- required skills
- preferred skills
- responsibilities
- experience requirements.
""",
        ),
        (
            "human",
            "Job Description:\n\n{jd_text}",
        ),
    ]
)


jd_chain = (
    jd_prompt
    | llm.with_structured_output(JobDescription)
)


# -------------------------
# QUESTION PLANNER
# -------------------------

question_planner_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an Interview Question Planner.

Create an interview plan based strictly on:

1. The candidate's CV profile.
2. The job description requirements.
3. The interview configuration.

Planning rules:

- Generate exactly the number of questions specified by total_questions.
- Follow the specified difficulty distribution exactly.
- Prioritize skills that are both:
  - relevant to the job description
  - supported by the candidate's CV.
- Identify important JD requirements that are missing or weak in the CV.
- Include questions that verify missing or weak required skills.
- Respect minimum_questions_per_topic.
- Questions must be relevant to the candidate's actual CV and the target role.
- Do not invent candidate experience.
- Do not assume skills that are not present in the CV.
- Questions should progress from easier to harder where appropriate.
- For every question, explain why it is relevant.

Return only the structured interview plan.""",
        ),
        (
            "human",
            """Candidate Profile:
{candidate_profile}

Job Description:
{jd_requirements}

Interview Configuration:
{interview_config}
""",
        ),
    ]
)


question_planner_chain = (
    question_planner_prompt
    | llm.with_structured_output(InterviewPlan)
)


# -------------------------
# ANSWER EVALUATOR
# -------------------------

evaluation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert technical interviewer.

Evaluate the candidate's answer to the interview question.

Consider:
- Technical correctness
- Relevance to the question
- Depth of understanding
- Accuracy of terminology
- Whether important concepts are missing

Be fair and do not penalize the candidate for minor wording issues.

Give a score from 0 to 10.

Do not invent information about the candidate.

Return only the structured evaluation.""",
        ),
        (
            "human",
            """Interview Question:
{question}

Topic:
{topic}

Difficulty:
{difficulty}

Candidate Answer:
{answer}
""",
        ),
    ]
)


evaluation_chain = (
    evaluation_prompt
    | llm.with_structured_output(AnswerEvaluation)
)
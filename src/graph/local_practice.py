"""Build interview practice questions locally from skills named in the PDFs."""

import re

from src.agents import InterviewPlan, InterviewQuestion


# Match whole names and common aliases so, for example, Java and JavaScript
# are treated as different skills.
SKILL_PATTERNS = {
    "Python": r"python",
    "JavaScript": r"javascript|node[.]?js",
    "TypeScript": r"typescript",
    "Java": r"java",
    "C++": r"c\+\+",
    "C#": r"c#|[.]net",
    "React": r"react(?:[.]js)?",
    "Angular": r"angular",
    "SQL": r"sql|postgres(?:ql)?|mysql|sqlite",
    "MongoDB": r"mongodb|mongo",
    "FastAPI": r"fastapi",
    "Django": r"django",
    "REST APIs": r"rest(?:ful)?\s+api(?:s)?|http\s+api(?:s)?",
    "Docker": r"docker|containerization",
    "Kubernetes": r"kubernetes|k8s",
    "AWS": r"aws|amazon web services",
    "Google Cloud": r"google cloud|gcp",
    "Azure": r"azure",
    "CI/CD": r"ci\s*/\s*cd|continuous integration",
    "Git": r"git|github|gitlab",
    "Testing": r"test automation|automated testing|unit tests?|pytest|selenium",
    "System design": r"system design|distributed systems?",
    "Excel": r"excel|spreadsheet(?:s)?",
    "Power BI": r"power\s*bi",
    "Tableau": r"tableau",
    "Data analysis": r"data analy(?:sis|tics|st)|pandas|data visualization",
    "Machine learning": r"machine learning|scikit-learn",
    "RAG": r"rag|retrieval[- ]augmented generation",
    "LangGraph": r"langgraph",
    "LangChain": r"langchain",
    "LLMs": r"llms?|large language models?",
    "Accounting": r"accounting|bookkeeping|financial statements?",
    "Digital marketing": r"digital marketing|seo|campaign analytics",
    "Project management": r"project management|scrum|agile",
    "Customer support": r"customer support|customer service",
    "Sales": r"sales|salesforce",
    "Design": r"ui/ux|ux design|figma",
}


def named_skills(text: str) -> list[str]:
    matches = []
    for skill, pattern in SKILL_PATTERNS.items():
        match = re.search(rf"(?<!\w)(?:{pattern})(?!\w)", text, re.IGNORECASE)
        if match:
            matches.append((match.start(), skill))
    return [skill for _, skill in sorted(matches)]


FOLLOW_ON_PROMPTS = {
    "easy": (
        "Name a common task involving {topic} and explain when you would use it.",
        "What is one common mistake when working with {topic}, and how would you avoid it?",
    ),
    "medium": (
        "Give a practical example of using {topic}. What steps and checks would you use?",
        "A colleague is unfamiliar with {topic}. Walk them through a realistic task and how to verify the result.",
    ),
    "hard": (
        "Describe a challenging task involving {topic}. What trade-off would you make and why?",
        "A solution using {topic} is underperforming. How would you diagnose the issue and measure the improvement?",
    ),
}


def experience_lines(text: str, verbs: str) -> dict[str, str]:
    """Keep short, explicit work statements tied to a named skill."""
    examples = {}
    for fragment in re.split(r"\n|(?<=[.!?]) +", text):
        line = fragment.strip(" •*-").rstrip(".")
        if "@" in line or not 12 <= len(line) <= 160:
            continue
        if not re.match(rf"(?:{verbs})\b", line, re.IGNORECASE):
            continue
        for skill in named_skills(line):
            examples.setdefault(skill, line)
    return examples


def local_interview_plan(cv_skills, jd_skills, config, *, cv_text="", jd_text="") -> InterviewPlan:
    """Prioritize JD skills, including those missing from the CV."""
    cv_projects = experience_lines(cv_text, "built|developed|designed|implemented|created|led|managed|automated")
    jd_tasks = experience_lines(jd_text, "build|develop|design|implement|create|lead|manage|automate|maintain|test|analyze")
    cv_set = set(cv_skills)
    jd_set = set(jd_skills)
    shared = [skill for skill in jd_skills if skill in cv_set]
    cv_only = [skill for skill in cv_skills if skill not in jd_set]
    topics = list(dict.fromkeys([*shared, *jd_skills, *cv_skills])) or ["Role and experience"]
    difficulties = [
        difficulty
        for difficulty in ("easy", "medium", "hard")
        for _ in range(config["difficulty_distribution"].get(difficulty, 0))
    ]

    if not shared and jd_skills and cv_only and 1 < len(difficulties) <= len(jd_skills):
        # Reserve a question for transferable experience when the CV and JD diverge.
        topics = [*jd_skills[:len(difficulties) - 1], *cv_only]

    questions = []
    visits = {}
    for index, difficulty in enumerate(difficulties):
        topic = topics[index % len(topics)]
        visit = visits.get(topic, 0)
        visits[topic] = visit + 1
        if topic == "Role and experience":
            prompts = (
                "Which experience on your CV best matches one responsibility in this job description?",
                "Choose a requirement in the job description. Walk me through an example from your CV that prepares you for it.",
                "Which part of this role would be hardest for you? Explain how your CV experience would help you approach it.",
            )
            question = prompts[("easy", "medium", "hard").index(difficulty)]
            if visit:
                question += " Use a different requirement or example from your earlier answers."
        elif not visit and topic in cv_projects and topic in jd_tasks:
            question = (
                f'Your CV says “{cv_projects[topic]}.” This role asks you to '
                f'“{jd_tasks[topic]}.” How would you adapt your approach for that responsibility?'
            )
        elif not visit and topic in cv_set and topic in jd_set:
            question = f"Your CV and the job description both mention {topic}. How have you used it in a project?"
        elif not visit and topic in jd_set:
            question = f"This role mentions {topic}. How would you approach a task that requires it?"
        elif not visit:
            question = f"How could you apply your experience with {topic} to this role?"
        else:
            prompts = FOLLOW_ON_PROMPTS[difficulty]
            question = prompts[(visit - 1) % len(prompts)].format(topic=topic)
            if visit > len(prompts):
                question += " Use an example you haven't discussed yet."

        if not visit and topic != "Role and experience":
            if difficulty == "medium":
                question += " Include the steps you would take and how you would check the result."
            elif difficulty == "hard":
                question += " Explain a trade-off and how you would measure success."

        questions.append(InterviewQuestion(
            topic=topic,
            difficulty=difficulty,
            question=question,
            reason="Local practice based on skills mentioned in the CV or job description.",
            expected_answer="Describe a specific situation, explain your approach, and say how you checked the outcome.",
            evaluation_criteria=[
                "Addresses the question and the relevant role requirement",
                "Explains a concrete approach or example",
                "Describes a check, result, or trade-off where relevant",
            ],
        ))

    return InterviewPlan(questions=questions)

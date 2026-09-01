import json
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.file_parser import extract_text_from_pdf
from src.graph.basic_state_graph import graph


app = FastAPI(
    title="AI Interview System",
    version="1.0.0",
)


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

# Allow the React frontend running on Vite to communicate
# with the FastAPI backend during local development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# FILE STORAGE
# ---------------------------------------------------------

DATA_DIR = Path("data")

CV_DIR = DATA_DIR / "cv"
JD_DIR = DATA_DIR / "jd"

CV_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

JD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "AI Interview System",
    }


# ---------------------------------------------------------
# UPLOAD FILES
# ---------------------------------------------------------

@app.post("/interview/upload")
async def upload_files(
    cv: UploadFile = File(...),
    jd: UploadFile = File(...),
):
    if cv.content_type != "application/pdf":
        raise ValueError("CV must be a PDF file.")

    if jd.content_type != "application/pdf":
        raise ValueError("JD must be a PDF file.")

    cv_path = CV_DIR / cv.filename
    jd_path = JD_DIR / jd.filename

    cv_path.write_bytes(
        await cv.read()
    )

    jd_path.write_bytes(
        await jd.read()
    )

    return {
        "message": "Files uploaded successfully",
        "cv_file_path": str(cv_path),
        "jd_file_path": str(jd_path),
    }


# ---------------------------------------------------------
# START INTERVIEW
# ---------------------------------------------------------

@app.post("/interview/start")
async def start_interview(
    session_id: str = Form(...),
    total_questions: int = Form(5),
    difficulty_distribution: str = Form(
        '{"easy": 1, "medium": 3, "hard": 1}'
    ),
    minimum_questions_per_topic: int = Form(1),
    cv: UploadFile = File(...),
    jd: UploadFile = File(...),
):
    # -----------------------------------------------------
    # Validate files
    # -----------------------------------------------------

    if cv.content_type != "application/pdf":
        raise ValueError("CV must be a PDF file.")

    if jd.content_type != "application/pdf":
        raise ValueError("JD must be a PDF file.")

    # -----------------------------------------------------
    # Validate interview configuration
    # -----------------------------------------------------

    if total_questions < 1:
        raise ValueError(
            "total_questions must be at least 1."
        )

    if minimum_questions_per_topic < 0:
        raise ValueError(
            "minimum_questions_per_topic "
            "cannot be negative."
        )

    try:
        difficulty_config = json.loads(
            difficulty_distribution
        )
    except json.JSONDecodeError:
        raise ValueError(
            "difficulty_distribution must be valid JSON."
        )

    if not isinstance(
        difficulty_config,
        dict,
    ):
        raise ValueError(
            "difficulty_distribution "
            "must be a JSON object."
        )

    for difficulty, count in difficulty_config.items():
        if not isinstance(count, int) or count < 0:
            raise ValueError(
                f"Invalid question count "
                f"for difficulty: {difficulty}"
            )

    if sum(difficulty_config.values()) != total_questions:
        raise ValueError(
            "The sum of difficulty_distribution "
            "must equal total_questions."
        )

    # -----------------------------------------------------
    # Save files
    # -----------------------------------------------------

    cv_path = CV_DIR / cv.filename
    jd_path = JD_DIR / jd.filename

    cv_path.write_bytes(
        await cv.read()
    )

    jd_path.write_bytes(
        await jd.read()
    )

    # -----------------------------------------------------
    # Extract PDF text
    # -----------------------------------------------------

    cv_text = extract_text_from_pdf(
        str(cv_path)
    )

    jd_text = extract_text_from_pdf(
        str(jd_path)
    )

    # -----------------------------------------------------
    # Interview configuration
    # -----------------------------------------------------

    interview_config = {
        "total_questions": total_questions,
        "difficulty_distribution": difficulty_config,
        "minimum_questions_per_topic": (
            minimum_questions_per_topic
        ),
    }

    # -----------------------------------------------------
    # Initial LangGraph state
    # -----------------------------------------------------

    initial_state = {
        "interview_config": interview_config,

        "session_id": session_id,

        "candidate_profile": {},
        "jd_requirements": {},
        "interview_plan": {},

        "current_question_index": 0,
        "current_question": "",
        "current_answer": "",

        "current_topic": "",
        "current_difficulty": "",

        "question_history": [],
        "evaluation_history": [],

        "interview_status": "not_started",
        "final_result": {},

        "cv_text": cv_text,
        "jd_text": jd_text,

        "cv_file_path": str(cv_path),
        "jd_file_path": str(jd_path),
    }

    # -----------------------------------------------------
    # LangGraph session configuration
    # -----------------------------------------------------

    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    # -----------------------------------------------------
    # Start graph
    # -----------------------------------------------------

    result = graph.invoke(
        initial_state,
        config=config,
    )

    # -----------------------------------------------------
    # Return first question
    # -----------------------------------------------------

    return {
        "message": "Interview started successfully",
        "session_id": session_id,
        "current_question": result[
            "current_question"
        ],
        "current_topic": result[
            "current_topic"
        ],
        "current_difficulty": result[
            "current_difficulty"
        ],
        "interview_status": result[
            "interview_status"
        ],
    }


# ---------------------------------------------------------
# SUBMIT ANSWER
# ---------------------------------------------------------

@app.post("/interview/{session_id}/answer")
def submit_answer(
    session_id: str,
    answer: str = Form(...),
):
    # -----------------------------------------------------
    # Validate answer
    # -----------------------------------------------------

    answer = answer.strip()

    if not answer:
        raise ValueError(
            "Answer cannot be empty."
        )

    # -----------------------------------------------------
    # Find interview session
    # -----------------------------------------------------

    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    # -----------------------------------------------------
    # Update current answer
    # -----------------------------------------------------

    graph.update_state(
        config,
        {
            "current_answer": answer,
        },
    )

    # -----------------------------------------------------
    # Resume interview graph
    # -----------------------------------------------------

    result = graph.invoke(
        None,
        config=config,
    )

    # -----------------------------------------------------
    # Interview continues
    # -----------------------------------------------------

    if result["interview_status"] != "completed":
        return {
            "session_id": session_id,
            "interview_status": result[
                "interview_status"
            ],
            "current_question": result[
                "current_question"
            ],
            "current_topic": result[
                "current_topic"
            ],
            "current_difficulty": result[
                "current_difficulty"
            ],
        }

    # -----------------------------------------------------
    # Interview completed
    # -----------------------------------------------------

    return {
        "session_id": session_id,
        "interview_status": "completed",
        "final_result": result[
            "final_result"
        ],
    }
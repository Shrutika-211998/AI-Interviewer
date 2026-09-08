import json
import os
from pathlib import Path
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from livekit import api

from src.file_parser import extract_text_from_pdf
from src.graph.basic_state_graph import (
    graph,
    final_result_node,
)


app = FastAPI(
    title="AI Interview System",
    version="1.0.0",
)


# ---------------------------------------------------------
# DEBUG LOGGING
# ---------------------------------------------------------

# Centralized API logging helper.
# Keeping logs consistent makes backend troubleshooting easier.
def log(message: str):
    print(f"[API DEBUG] {message}", flush=True)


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
    log("Health check requested.")

    return {
        "status": "ok",
        "service": "AI Interview System",
    }


@app.get("/interview/{session_id}")
async def get_interview_state(session_id: str):
    """
    Return the current interview question/state for the voice agent.

    The voice agent uses this endpoint to synchronize its spoken
    question with the LangGraph interview state.

    This prevents the voice layer from accidentally asking a
    different question such as the initial greeting while
    LangGraph is already waiting for Q1.
    """

    try:
        log(
            f"Fetching interview state. "
            f"session_id={session_id}"
        )

        # Read the current LangGraph checkpoint/state.
        state = graph.get_state(
            {
                "configurable": {
                    "thread_id": session_id,
                }
            }
        )

        values = state.values

        return {
            "session_id": session_id,
            "interview_status": values.get(
                "interview_status",
                "",
            ),
            "current_question": values.get(
                "current_question",
                "",
            ),
            "current_topic": values.get(
                "current_topic",
                "",
            ),
            "current_difficulty": values.get(
                "current_difficulty",
                "",
            ),
        }

    except Exception as exc:
        log(
            f"Failed to fetch interview state. "
            f"session_id={session_id}, "
            f"error={type(exc).__name__}: {exc}"
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to fetch interview state.",
        )

# ---------------------------------------------------------
# LIVEKIT TOKEN
# ---------------------------------------------------------

@app.get("/livekit/token")
def create_livekit_token(
    identity: str = "candidate",
    room: str = "ai-interview",
):
    log(
        f"Creating LiveKit token. "
        f"identity={identity}, room={room}"
    )

    token = api.AccessToken(
        os.getenv("LIVEKIT_API_KEY"),
        os.getenv("LIVEKIT_API_SECRET"),
    ).with_identity(
        identity
    ).with_grants(
        api.VideoGrants(
            room_join=True,
            room=room,
        )
    )

    return {
        "token": token.to_jwt(),
        "room": room,
        "identity": identity,
    }


# ---------------------------------------------------------
# UPLOAD FILES
# ---------------------------------------------------------

@app.post("/interview/upload")
async def upload_files(
    cv: UploadFile = File(...),
    jd: UploadFile = File(...),
):
    log("Uploading CV and JD files.")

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

    log("CV and JD files uploaded successfully.")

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
    log(
        f"Starting interview. "
        f"session_id={session_id}"
    )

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

        # Hidden evaluation reference.
        # Candidate ला हे values कधीही return/show करायचे नाहीत.
        "current_expected_answer": "",
        "current_evaluation_criteria": [],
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

    log(
        f"Interview started successfully. "
        f"session_id={session_id}, "
        f"question={result['current_question']}"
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
    log(
        f"Answer submission received. "
        f"session_id={session_id}"
    )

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
        log(
            f"Interview continues. "
            f"session_id={session_id}, "
            f"next_question="
            f"{result['current_question']}"
        )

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
    # Interview completed normally
    # -----------------------------------------------------

    log(
        f"Interview completed normally. "
        f"session_id={session_id}"
    )

    return {
        "session_id": session_id,
        "interview_status": "completed",
        "final_result": result[
            "final_result"
        ],
    }


# ---------------------------------------------------------
# FINALIZE / STOP INTERVIEW
# ---------------------------------------------------------

@app.post("/interview/{session_id}/finalize")
def finalize_interview(
    session_id: str,
):
    """
    Finalize an interview when the candidate presses
    "Stop Interview" before reaching the normal question limit.

    Important:
    - The frontend does NOT calculate the score.
    - LangGraph remains the source of truth.
    - Only answers that have already been evaluated are included.
    - The currently unanswered question is not scored.
    """

    log(
        f"Finalize request received. "
        f"session_id={session_id}"
    )

    # -----------------------------------------------------
    # LangGraph session configuration
    # -----------------------------------------------------

    config = {
        "configurable": {
            "thread_id": session_id,
        }
    }

    # -----------------------------------------------------
    # Read the current checkpointed state
    # -----------------------------------------------------

    checkpoint = graph.get_state(config)

    if checkpoint is None or not checkpoint.values:
        log(
            f"No LangGraph state found. "
            f"session_id={session_id}"
        )

        raise ValueError(
            "Interview session was not found."
        )

    state = checkpoint.values

    log(
        f"Current interview state loaded. "
        f"session_id={session_id}, "
        f"evaluations="
        f"{len(state.get('evaluation_history', []))}"
    )

    # -----------------------------------------------------
    # Prevent duplicate finalization
    # -----------------------------------------------------

    if state.get("interview_status") == "completed":
        log(
            f"Interview already completed. "
            f"Returning existing final result. "
            f"session_id={session_id}"
        )

        return {
            "session_id": session_id,
            "interview_status": "completed",
            "final_result": state.get(
                "final_result",
                {},
            ),
        }

    # -----------------------------------------------------
    # Require at least one evaluated answer
    # -----------------------------------------------------

    evaluation_history = state.get(
        "evaluation_history",
        [],
    )

    if not evaluation_history:
        log(
            f"Cannot finalize interview because "
            f"no answer has been evaluated yet. "
            f"session_id={session_id}"
        )

        raise ValueError(
            "Please answer at least one interview "
            "question before ending the interview."
        )

    # -----------------------------------------------------
    # Calculate final result using LangGraph logic
    # -----------------------------------------------------

    final_state_update = final_result_node(
        state
    )

    # -----------------------------------------------------
    # Persist final result in LangGraph checkpoint
    # -----------------------------------------------------

    graph.update_state(
        config,
        final_state_update,
    )

    log(
        f"Interview finalized successfully. "
        f"session_id={session_id}"
    )

    log(
        f"Final result: "
        f"{final_state_update['final_result']}"
    )

    # -----------------------------------------------------
    # Return final report data
    # -----------------------------------------------------

    return {
        "session_id": session_id,
        "interview_status": "completed",
        "final_result": final_state_update[
            "final_result"
        ],
    }
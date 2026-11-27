import json
import os
from datetime import timedelta
from hashlib import sha256
from secrets import compare_digest, token_urlsafe
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request, APIRouter, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from livekit import api
from pypdf.errors import PdfReadError

from src.file_parser import extract_text_from_pdf
from src.graph.basic_state_graph import (
    open_interview_graph,
    final_result_node,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("INTERVIEW_CHECKPOINT_PATH") or DATA_DIR / "interviews.sqlite")
    with open_interview_graph(path) as graph:
        app.state.interview_graph = graph
        yield


app = FastAPI(
    lifespan=lifespan,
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

DATA_DIR = Path(os.getenv("INTERVIEW_DATA_DIR") or "data")
MAX_PDF_BYTES = 10 * 1024 * 1024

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

routes = APIRouter()


@routes.get("/health")
def health_check():
    log("Health check requested.")

    return {
        "status": "ok",
        "service": "AI Interview System",
    }


# Bound memory use while serializing mutations to each session.
SESSION_LOCKS = tuple(Lock() for _ in range(64))
REVIEWING_SESSIONS = set()


def read_pdf_upload(upload: UploadFile) -> bytes:
    if upload.content_type != "application/pdf":
        raise HTTPException(400, "CV and JD files must be PDFs.")
    content = upload.file.read(MAX_PDF_BYTES + 1)
    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(413, "Each PDF must be 10 MiB or smaller.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(400, "Upload a valid PDF file.")
    return content


def token_digest(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def require_session_access(request: Request, state, *, allow_agent=False):
    """Check the candidate token or a separately configured agent credential."""
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not credential:
        raise HTTPException(401, "Interview credentials are required.")
    agent_key = os.getenv("INTERVIEW_AGENT_KEY")
    if allow_agent and agent_key and compare_digest(token_digest(credential), token_digest(agent_key)):
        return True
    if not state or not compare_digest(token_digest(credential), state.get("session_token_digest", "")):
        raise HTTPException(404, "Interview session was not found.")
    return False


def interview_response(session_id, state):
    """Return the same public state to the browser and voice agent."""
    fields = (
        "interview_status", "interview_stage", "current_question",
        "current_topic", "current_difficulty", "current_question_type",
        "current_question_id", "current_parent_question_id",
        "current_question_index", "current_follow_up_count", "current_turn_id",
    )
    response = {"session_id": session_id, **{key: state.get(key) for key in fields}}
    response["reviewing_answer"] = session_id in REVIEWING_SESSIONS
    plan = state.get("interview_plan")
    response["total_questions"] = len(plan.questions) if plan else 0
    response["is_final_question"] = (
        state.get("current_question_type") == "primary"
        and state.get("current_question_index", -1) + 1 == response["total_questions"]
    )
    if state.get("interview_status") == "completed":
        response["final_result"] = state["final_result"]
        response["closing_audio_pending"] = (
            state.get("completion_origin") == "voice" and not state.get("closing_audio_complete")
        )
    return response


@routes.get("/interview/{session_id}")
def get_interview_state(session_id: str, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    graph = request.app.state.interview_graph
    config = {"configurable": {"thread_id": session_id}}
    state = graph.get_state(config).values
    require_session_access(request, state, allow_agent=True)
    if not state:
        raise HTTPException(404, "Interview session was not found.")
    return interview_response(session_id, state)


# ---------------------------------------------------------
# LIVEKIT TOKEN
# ---------------------------------------------------------

@routes.get("/livekit/token")
def create_livekit_token(request: Request, response: Response, room: str):
    graph = request.app.state.interview_graph
    state = graph.get_state({"configurable": {"thread_id": room}}).values
    require_session_access(request, state)
    if state["interview_status"] != "in_progress":
        raise HTTPException(409, "This interview is closed.")

    livekit_url = os.getenv("LIVEKIT_URL")
    api_key = os.getenv("LIVEKIT_API_KEY")
    api_secret = os.getenv("LIVEKIT_API_SECRET")
    if not all((livekit_url, api_key, api_secret)):
        raise HTTPException(503, "Voice service is not configured.")

    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(f"candidate-{room}")
        .with_ttl(timedelta(minutes=10))
        .with_grants(api.VideoGrants(room_join=True, room=room, can_publish_data=False))
        .to_jwt()
    )
    response.headers["Cache-Control"] = "no-store"
    return {"token": token, "server_url": livekit_url}


# ---------------------------------------------------------
# UPLOAD FILES
# ---------------------------------------------------------

@routes.post("/interview/upload")
def upload_files(
    request: Request,
    cv: UploadFile = File(...),
    jd: UploadFile = File(...),
):
    # This standalone upload route is for trusted server-side callers.
    require_session_access(request, {}, allow_agent=True)
    cv_bytes = read_pdf_upload(cv)
    jd_bytes = read_pdf_upload(jd)
    cv_path = CV_DIR / f"{uuid4().hex}.pdf"
    jd_path = JD_DIR / f"{uuid4().hex}.pdf"
    cv_path.write_bytes(cv_bytes)
    jd_path.write_bytes(jd_bytes)
    return {
        "message": "Files uploaded successfully",
        "cv_file_path": str(cv_path),
        "jd_file_path": str(jd_path),
    }


# ---------------------------------------------------------
# START INTERVIEW
# ---------------------------------------------------------

@routes.post("/interview/start")
def start_interview(
    request: Request,
    response: Response,
    total_questions: int = Form(5),
    difficulty_distribution: str = Form(
        '{"easy": 1, "medium": 3, "hard": 1}'
    ),
    minimum_questions_per_topic: int = Form(1),
    cv: UploadFile = File(...),
    jd: UploadFile = File(...),
):
    session_id = uuid4().hex
    session_token = token_urlsafe(32)
    response.headers["Cache-Control"] = "no-store"

    log(
        f"Starting interview. "
        f"session_id={session_id}"
    )

    # -----------------------------------------------------
    # Validate files
    # -----------------------------------------------------

    cv_bytes = read_pdf_upload(cv)
    jd_bytes = read_pdf_upload(jd)

    # -----------------------------------------------------
    # Validate interview configuration
    # -----------------------------------------------------

    if total_questions < 1:
        raise HTTPException(400, "total_questions must be at least 1."
        )

    if minimum_questions_per_topic < 0:
        raise HTTPException(400, "minimum_questions_per_topic "
            "cannot be negative."
        )

    try:
        difficulty_config = json.loads(
            difficulty_distribution
        )
    except json.JSONDecodeError:
        raise HTTPException(400, "difficulty_distribution must be valid JSON."
        )

    if not isinstance(
        difficulty_config,
        dict,
    ):
        raise HTTPException(400, "difficulty_distribution "
            "must be a JSON object."
        )

    for difficulty, count in difficulty_config.items():
        if difficulty not in {"easy", "medium", "hard"} or type(count) is not int or count < 0:
            raise HTTPException(400, f"Invalid question count "
                f"for difficulty: {difficulty}"
            )

    if sum(difficulty_config.values()) != total_questions:
        raise HTTPException(400, "The sum of difficulty_distribution "
            "must equal total_questions."
        )

    # -----------------------------------------------------
    # Save files
    # -----------------------------------------------------

    cv_path = CV_DIR / f"{uuid4().hex}.pdf"
    jd_path = JD_DIR / f"{uuid4().hex}.pdf"

    cv_path.write_bytes(cv_bytes)
    jd_path.write_bytes(jd_bytes)

    # -----------------------------------------------------
    # Extract PDF text
    # -----------------------------------------------------

    try:
        cv_text = extract_text_from_pdf(str(cv_path))
        jd_text = extract_text_from_pdf(str(jd_path))
    except (PdfReadError, ValueError) as exc:
        cv_path.unlink(missing_ok=True)
        jd_path.unlink(missing_ok=True)
        raise HTTPException(400, "Upload readable CV and JD PDFs.") from exc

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
        "session_token_digest": token_digest(session_token),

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

    graph = request.app.state.interview_graph
    with SESSION_LOCKS[hash(session_id) % len(SESSION_LOCKS)]:
        if graph.get_state(config).values:
            raise HTTPException(409, "An interview with this session ID already exists.")
        result = graph.invoke(initial_state, config=config)

    log(
        f"Interview started successfully. "
        f"session_id={session_id}, "
        f"question={result['current_question']}"
    )

    # -----------------------------------------------------
    # Return first question
    # -----------------------------------------------------

    voice_available = all(
        os.getenv(key) for key in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    )
    return {
        **interview_response(session_id, result),
        "session_token": session_token,
        "voice_available": voice_available,
    }


@routes.post("/interview/{session_id}/answer")
def submit_answer(
    session_id: str,
    request: Request,
    answer: str = Form(...),
    turn_id: str = Form(...),
):
    graph = request.app.state.interview_graph
    answer = answer.strip()
    if not answer:
        raise HTTPException(400, "Answer cannot be empty.")

    config = {"configurable": {"thread_id": session_id}}
    with SESSION_LOCKS[hash(session_id) % len(SESSION_LOCKS)]:
        checkpoint = graph.get_state(config)
        state = checkpoint.values
        from_voice = require_session_access(request, state, allow_agent=True)
        if not state:
            raise HTTPException(404, "Interview session was not found.")
        if state["interview_status"] == "completed":
            return interview_response(session_id, state)
        if turn_id != state.get("current_turn_id"):
            raise HTTPException(409, "This question has already moved on.")

        # Save the answer on the paused question before resuming the graph.
        REVIEWING_SESSIONS.add(session_id)
        try:
            graph.update_state(checkpoint.config, {
                "current_answer": answer,
                "completion_origin": "voice" if from_voice else "text",
            })
            result = graph.invoke(None, config=config)
        finally:
            REVIEWING_SESSIONS.discard(session_id)
    return interview_response(session_id, result)


@routes.post("/interview/{session_id}/finalize")
def finalize_interview(session_id: str, request: Request):
    graph = request.app.state.interview_graph
    config = {"configurable": {"thread_id": session_id}}
    with SESSION_LOCKS[hash(session_id) % len(SESSION_LOCKS)]:
        state = graph.get_state(config).values
        require_session_access(request, state)
        if not state:
            raise HTTPException(404, "Interview session was not found.")
        if state["interview_status"] == "completed":
            return interview_response(session_id, state)
        result = {**final_result_node(state), "completion_origin": "manual"}
        graph.update_state(config, result, as_node="final_result")
    return interview_response(session_id, result)


@routes.post("/interview/{session_id}/closing-audio-complete", status_code=204)
def mark_closing_audio_complete(session_id: str, request: Request):
    graph = request.app.state.interview_graph
    config = {"configurable": {"thread_id": session_id}}
    with SESSION_LOCKS[hash(session_id) % len(SESSION_LOCKS)]:
        state = graph.get_state(config).values
        if not require_session_access(request, state, allow_agent=True):
            raise HTTPException(403, "Voice worker credentials are required.")
        if not state:
            raise HTTPException(404, "Interview session was not found.")
        if state.get("interview_status") != "completed" or state.get("completion_origin") != "voice":
            raise HTTPException(409, "No voice completion is pending.")
        if not state.get("closing_audio_complete"):
            graph.update_state(config, {"closing_audio_complete": True}, as_node="final_result")
    return Response(status_code=204)


# The worker keeps its existing API paths. The built browser uses /api.
app.include_router(routes)
app.include_router(routes, prefix="/api", include_in_schema=False)

frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if (frontend_dist / "index.html").is_file():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")

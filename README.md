# Intervue AI

Intervue AI is a voice-first mock technical interview app. Upload a CV and a job description as PDFs, answer questions about the role, and get feedback you can use to prepare for a real interview.

## How an interview works

1. **Upload documents.** FastAPI extracts the PDF text. The question planner uses skills from both documents and, when it can match a CV project to a JD responsibility, asks how you would apply that experience to the role.
2. **Practice out loud or type.** LiveKit handles the spoken interview. LangGraph tracks the current question, evaluates the answer and can ask a focused follow-up. Say “I don't know” to move on.
3. **Finish and review.** The interface marks the final main question. In voice mode, it waits for the closing message before opening the report. Use **End interview** to finish early.
4. **Act on the report.** The report shows your score, evidence from your answer and a concrete improvement for your next attempt.

## Scoring

| KPI | Points |
| --- | ---: |
| Technical accuracy | 4 |
| Coverage of the question criteria | 3 |
| Relevance to the question | 1 |
| Clarity of the explanation or example | 1 |
| Confidence in how the answer is expressed | 1 |

The confidence point uses how directly the answer is expressed in the transcript. Accent, pauses and speech rate do not affect it. The overall score averages the main questions reached. Skips count as zero. Follow-ups can improve the associated question's score, and unreached questions do not enter the average.

## Run locally

Requires Python 3.12, Node.js 22.12 or later, and npm.

```bash
git clone https://github.com/Shrutika-211998/AI-Interviewer.git
cd AI-Interviewer
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the virtual environment with `.\.venv\Scripts\Activate.ps1`.

Create a `.env` in the repository root. Fill the Gemini key for live scoring, and the LiveKit values for voice. Keep the values server-side.

```dotenv
USE_MOCKS=false
USE_LOCAL_PLANNING=true
GOOGLE_API_KEY=
LIVEKIT_URL=
LIVEKIT_API_KEY=
LIVEKIT_API_SECRET=
INTERVIEW_AGENT_KEY=
BACKEND_URL=http://127.0.0.1:8000
```

Generate the shared `INTERVIEW_AGENT_KEY` with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Set the same value for the API and voice worker. `GEMINI_MODEL` optionally overrides the default `gemini-3.1-flash-lite`.

| Configuration | Question planning | Scoring |
| --- | --- | --- |
| `USE_MOCKS=true` | Local CV and JD skill matching | Sample scoring with clear labeling |
| `USE_MOCKS=false`, `USE_LOCAL_PLANNING=true` | Local CV and JD planning | Live Gemini KPI evaluation |
| `USE_MOCKS=false`, `USE_LOCAL_PLANNING=false` | Gemini CV/JD analysis and planning | Live Gemini KPI evaluation |

Text practice works without LiveKit credentials. If you also want to run without a Gemini key, set `USE_MOCKS=true`.

Run the API and optional voice worker in separate terminals from the repository root.

```bash
python -m uvicorn src.api:app --port 8000
```

```bash
python -m voice_agent.agent start
```

Run the frontend in a third terminal.

```bash
cd frontend
npm ci
npm run dev
```

Open the Vite URL shown in the terminal. For voice practice, allow microphone access when the browser asks.

## Project structure

| Path | Purpose |
| --- | --- |
| `frontend/` | React interview screen and report |
| `src/api.py` | FastAPI session, token and report endpoints |
| `src/graph/` | LangGraph interview state, question planning and scoring flow |
| `src/agents.py` | Gemini prompts and structured evaluation models |
| `voice_agent/agent.py` | LiveKit speech transcription, turn handling and audio playback |

The backend stores checkpoints in `data/interviews.sqlite` by default. Use one API worker with SQLite. Set `INTERVIEW_DATA_DIR` to a private persistent directory, or set `INTERVIEW_CHECKPOINT_PATH` to override the database path. Keep uploaded CVs, reports, database files and credentials outside version control.

For a private deployment, build the frontend with `npm run build` inside `frontend/` before starting the API. FastAPI serves the built UI and the `/api` routes. Use HTTPS and an access gateway with request limits before exposing it.

## Checks

```bash
USE_MOCKS=true python -m src.test_graph
cd frontend
npm run build
```

The graph check covers interview progression, skipping questions, follow-ups, report counts and resuming a paused follow-up from SQLite.

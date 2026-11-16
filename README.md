# AI Interviewer

An intelligent, autonomous voice-enabled and conversational AI interviewer system powered by **LangGraph**, **LangChain**, **Google Gemini (Google GenAI)**, and **LiveKit**.

## 🌟 Overview

**AI Interviewer** automates and elevates candidate technical and behavioural interviews through interactive, real-time voice and text-based dialogue. Built using a graph-based agent workflow architecture (LangGraph), the system intelligently conducts structured interview rounds, parses candidate resumes and job descriptions, asks relevant follow-up questions, and evaluates response quality in real time.

---

## ✨ Features

- 🎙️ **Real-Time Voice Interaction**: Multi-modal voice support powered by **LiveKit** SDK and Google Cloud Speech-to-Text (STT) & Text-to-Speech (TTS).
- 🧠 **LangGraph Orchestration**: Dynamic graph-based state machine managing interview flow, state transitions, question selection, and feedback loops.
- 📄 **Resume & Job Description Parsing**: Intelligent document processing module (`src/file_parser.py`) to tailor questions according to candidate profile and role requirements.
- ⚛️ **Modern Web Frontend**: Clean React + Vite web dashboard (`frontend/`) providing seamless interaction for candidates and interviewers.
- 🔌 **FastAPI Backend Services**: RESTful API suite (`src/api.py`) exposing workflow execution endpoints, file parsing, and session management.

---

## 🏗️ Repository Architecture

```
AI-Interviewer/
├── frontend/             # React + Vite web UI for candidate sessions
├── src/                  # Core backend application code
│   ├── agents.py         # LLM prompt templates and agent logic
│   ├── api.py            # FastAPI API endpoints
│   ├── file_parser.py    # Document parsing for candidate resumes & JDs
│   └── graph/            # LangGraph workflows and state management
│       ├── basic_state_graph.py
│       └── state.py
├── voice_agent/          # Real-time voice interaction service
│   └── agent.py          # Real-time voice interaction service
├── examples/             # Code examples and standalone workflow runners
│   └── basic_graph.py    # Minimal LangGraph example script
└── requirements.txt      # Python dependencies
```

---

## 🛠️ Tech Stack

- **Frameworks & Agents**: LangGraph, LangChain, LangSmith
- **LLM Engine**: Google GenAI SDK (`google-genai`), Gemini LLM, OpenAI
- **Voice & Media**: LiveKit SDK (`livekit-agents`, `livekit-plugins-google`), Google Cloud Speech-to-Text, Google Cloud Text-to-Speech
- **Backend API**: FastAPI, Uvicorn
- **Frontend UI**: React, Vite

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+ & npm
- Google Cloud API Key / Gemini API Key
- LiveKit Server credentials

### 1. Installation

Clone the repository:
```bash
git clone https://github.com/Shrutika-211998/AI-Interviewer.git
cd AI-Interviewer
```

Install backend dependencies:
```bash
pip install -r requirements.txt
```

### 2. Running the System

Run the FastAPI backend service:
```bash
uvicorn src.api:app --reload
```

Run the real-time voice agent:
```bash
python -m voice_agent.agent dev
```

Run the frontend:
```bash
cd frontend
npm install
npm run dev
```

---

## 📄 License

This project is open-source and available under the MIT License.

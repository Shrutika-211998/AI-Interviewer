import { useEffect, useRef, useState } from "react";
import {
  Room,
  RoomEvent,
  Track,
} from "livekit-client";
import "./index.css";

const API_URL = "/api";
const LIVEKIT_URL = "wss://ai-interviewer-ylpcc1pi.livekit.cloud";

function App() {
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem("intervue-theme") || "dark";
  });

  const [screen, setScreen] = useState("setup");

  const [cvFile, setCvFile] = useState(null);
  const [jdFile, setJdFile] = useState(null);

  const [sessionId, setSessionId] = useState("");

  // Current LangGraph interview state.
  const [question, setQuestion] = useState("");
  const [topic, setTopic] = useState("");
  const [difficulty, setDifficulty] = useState("");
  const [interviewStage, setInterviewStage] = useState("");
  const [questionType, setQuestionType] = useState("");
  const [questionId, setQuestionId] = useState("");
  const [parentQuestionId, setParentQuestionId] = useState("");
  const [questionIndex, setQuestionIndex] = useState(0);
  const [followUpCount, setFollowUpCount] = useState(0);

  const [answer, setAnswer] = useState("");
  const [questionNumber, setQuestionNumber] = useState(1);

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [endingInterview, setEndingInterview] = useState(false);
  const [showStopModal, setShowStopModal] = useState(false);
  const [error, setError] = useState("");

  const [voiceConnected, setVoiceConnected] = useState(false);
  const [micEnabled, setMicEnabled] = useState(false);
  const [interviewerSpeaking, setInterviewerSpeaking] = useState(false);

  const roomRef = useRef(null);
  const audioElementsRef = useRef([]);
  const mainRef = useRef(null);

  // Prevent multiple answer requests from being sent at the same time.
  const processingAnswerRef = useRef(false);

  // ---------------------------------------------------------------------------
  // Theme
  // ---------------------------------------------------------------------------

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("intervue-theme", theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  };

  // ---------------------------------------------------------------------------
  // API response helper
  // ---------------------------------------------------------------------------

  const readResponse = async (response) => {
    const contentType = response.headers.get("content-type") || "";
    const raw = await response.text();

    if (!raw.trim()) {
      throw new Error(
        `Server returned an empty response (${response.status}).`
      );
    }

    if (contentType.includes("application/json")) {
      try {
        return JSON.parse(raw);
      } catch {
        throw new Error("Server returned invalid JSON.");
      }
    }

    if (!response.ok) {
      throw new Error(
        `Server error (${response.status}): ${raw.slice(0, 180)}`
      );
    }

    throw new Error("Server returned an unexpected response format.");
  };

  // ---------------------------------------------------------------------------
  // Apply LangGraph state to frontend
  // ---------------------------------------------------------------------------

  const applyInterviewState = (data) => {
    /*
     * LangGraph is the source of truth.
     * The frontend only displays the state returned by the backend.
     */

    setQuestion(data.current_question || "");
    setTopic(data.current_topic || "");
    setDifficulty(data.current_difficulty || "");

    setInterviewStage(data.interview_stage || "");
    setQuestionType(data.current_question_type || "");
    setQuestionId(data.current_question_id || "");
    setParentQuestionId(data.current_parent_question_id || "");

    setQuestionIndex(
      Number.isFinite(Number(data.current_question_index))
        ? Number(data.current_question_index)
        : 0
    );

    setFollowUpCount(
      Number.isFinite(Number(data.current_follow_up_count))
        ? Number(data.current_follow_up_count)
        : 0
    );

    /*
     * Primary technical questions use the LangGraph question index.
     * Introduction and follow-up questions should not increment the
     * displayed primary question number.
     */
    if (data.current_question_type === "primary") {
      setQuestionNumber(
        Number.isFinite(Number(data.current_question_index))
          ? Number(data.current_question_index) + 1
          : 1
      );
    }
  };

  // ---------------------------------------------------------------------------
  // LiveKit cleanup
  // ---------------------------------------------------------------------------

  const cleanupLiveKit = async () => {
    console.log("[APP DEBUG] Cleaning up LiveKit connection.");

    if (roomRef.current) {
      try {
        await roomRef.current.disconnect();
      } catch (err) {
        console.warn("[APP DEBUG] LiveKit cleanup error:", err);
      }

      roomRef.current = null;
    }

    audioElementsRef.current.forEach((element) => {
      try {
        element.pause();
        element.srcObject = null;
        element.remove();
      } catch {
        // Ignore cleanup errors.
      }
    });

    audioElementsRef.current = [];

    setVoiceConnected(false);
    setMicEnabled(false);
    setInterviewerSpeaking(false);
  };

  // ---------------------------------------------------------------------------
  // LiveKit connection
  // ---------------------------------------------------------------------------

  const connectToLiveKit = async (roomName) => {
    try {
      console.log("[APP DEBUG] Connecting to LiveKit:", roomName);

      setError("");

      const response = await fetch(
        `${API_URL}/livekit/token?room=${encodeURIComponent(roomName)}`
      );

      const data = await readResponse(response);

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to get LiveKit token."
        );
      }

      if (!data.token) {
        throw new Error("LiveKit token was not returned.");
      }

      const room = new Room();

      // Attach AI interviewer audio to the browser.
      room.on(
        RoomEvent.TrackSubscribed,
        (track) => {
          if (track.kind === Track.Kind.Audio) {
            const audioElement = track.attach();

            audioElement.autoplay = true;
            audioElement.setAttribute("playsinline", "true");

            document.body.appendChild(audioElement);
            audioElementsRef.current.push(audioElement);

            console.log("[APP DEBUG] Interviewer audio track attached.");
          }
        }
      );

      room.on(
        RoomEvent.TrackUnsubscribed,
        (track) => {
          track.detach().forEach((element) => {
            element.remove();
          });
        }
      );

      // Detect when the remote interviewer is speaking.
      room.on(
        RoomEvent.ActiveSpeakersChanged,
        (speakers) => {
          const agentSpeaking = speakers.some(
            (participant) => !participant.isLocal
          );

          setInterviewerSpeaking(agentSpeaking);
        }
      );

      room.on(RoomEvent.Disconnected, () => {
        console.log("[APP DEBUG] LiveKit disconnected.");

        setVoiceConnected(false);
        setMicEnabled(false);
        setInterviewerSpeaking(false);
      });

      await room.connect(LIVEKIT_URL, data.token);

      roomRef.current = room;

      setVoiceConnected(true);

      // Enable candidate microphone automatically.
      await room.localParticipant.setMicrophoneEnabled(true);

      setMicEnabled(true);

      console.log(
        "[APP DEBUG] LiveKit connected and microphone enabled."
      );
    } catch (err) {
      console.error("[APP DEBUG] LiveKit connection error:", err);

      setVoiceConnected(false);
      setMicEnabled(false);

      setError(
        err.message ||
          "Unable to connect to the voice interviewer."
      );
    }
  };

  // ---------------------------------------------------------------------------
  // Microphone
  // ---------------------------------------------------------------------------

  const toggleMicrophone = async () => {
    if (!roomRef.current) {
      if (sessionId) {
        await connectToLiveKit(sessionId);
      }

      return;
    }

    try {
      const nextState = !micEnabled;

      await roomRef.current.localParticipant.setMicrophoneEnabled(
        nextState
      );

      setMicEnabled(nextState);

      console.log(
        `[APP DEBUG] Microphone ${
          nextState ? "enabled" : "disabled"
        }.`
      );
    } catch (err) {
      console.error("[APP DEBUG] Microphone error:", err);

      setError(
        err.message ||
          "Unable to change microphone state."
      );
    }
  };

  // ---------------------------------------------------------------------------
  // Start interview
  // ---------------------------------------------------------------------------

  const startInterview = async () => {
    setError("");

    if (!cvFile || !jdFile) {
      setError("Please upload both your CV and Job Description.");
      return;
    }

    const newSessionId = `session-${Date.now()}`;

    const formData = new FormData();

    formData.append("session_id", newSessionId);
    formData.append("total_questions", "5");

    formData.append(
      "difficulty_distribution",
      JSON.stringify({
        easy: 1,
        medium: 3,
        hard: 1,
      })
    );

    formData.append("minimum_questions_per_topic", "1");

    formData.append("cv", cvFile);
    formData.append("jd", jdFile);

    try {
      setLoading(true);

      console.log(
        "[APP DEBUG] Starting interview:",
        newSessionId
      );

      const response = await fetch(
        `${API_URL}/interview/start`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await readResponse(response);

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to start the interview."
        );
      }

      console.log(
        "[APP DEBUG] Interview started.",
        {
          stage: data.interview_stage,
          type: data.current_question_type,
          questionId: data.current_question_id,
        }
      );

      setSessionId(data.session_id);

      applyInterviewState(data);

      setAnswer("");
      setResult(null);
      setShowStopModal(false);
      setEndingInterview(false);

      processingAnswerRef.current = false;

      setScreen("interview");

      /*
       * Wait until the interview screen is rendered before connecting
       * the browser to the LiveKit room.
       */
      setTimeout(() => {
        connectToLiveKit(newSessionId);
      }, 300);
    } catch (err) {
      console.error("[APP DEBUG] Start interview error:", err);

      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  // ---------------------------------------------------------------------------
  // Submit text answer
  // ---------------------------------------------------------------------------

  const submitAnswer = async () => {
    setError("");

    if (!sessionId) {
      setError("Interview session is not available.");
      return;
    }

    if (!answer.trim()) {
      setError("Please enter an answer before submitting.");
      return;
    }

    if (processingAnswerRef.current) {
      console.log(
        "[APP DEBUG] Answer submission already in progress."
      );

      return;
    }

    processingAnswerRef.current = true;

    const formData = new FormData();
    formData.append("answer", answer);

    try {
      setLoading(true);

      console.log(
        `[APP DEBUG] Submitting text answer for ${sessionId}.`
      );

      const response = await fetch(
        `${API_URL}/interview/${sessionId}/answer`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await readResponse(response);

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to submit the answer."
        );
      }

      console.log(
        "[APP DEBUG] Answer processed.",
        {
          stage: data.interview_stage,
          type: data.current_question_type,
          questionId: data.current_question_id,
          status: data.interview_status,
        }
      );

      // Interview finished.
      if (data.interview_status === "completed") {
        console.log(
          "[APP DEBUG] Interview completed normally."
        );

        await cleanupLiveKit();

        setResult(data.final_result);
        setScreen("result");

        return;
      }

      // Interview continues.
      applyInterviewState(data);

      setAnswer("");
    } catch (err) {
      console.error(
        "[APP DEBUG] Submit answer error:",
        err
      );

      setError(err.message);
    } finally {
      processingAnswerRef.current = false;
      setLoading(false);
    }
  };

  // ---------------------------------------------------------------------------
  // Stop interview
  // ---------------------------------------------------------------------------

  const requestStopInterview = () => {
    if (!sessionId || endingInterview) {
      return;
    }

    console.log(
      "[APP DEBUG] Stop Interview requested."
    );

    setError("");
    setShowStopModal(true);
  };

  // ---------------------------------------------------------------------------
  // Finalize interview
  // ---------------------------------------------------------------------------

  const confirmStopInterview = async () => {
    if (!sessionId) {
      setError("Interview session is not available.");
      setShowStopModal(false);

      return;
    }

    try {
      setEndingInterview(true);
      setLoading(true);
      setError("");

      console.log(
        `[APP DEBUG] Finalizing interview: ${sessionId}`
      );

      const response = await fetch(
        `${API_URL}/interview/${sessionId}/finalize`,
        {
          method: "POST",
        }
      );

      const data = await readResponse(response);

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to finalize the interview."
        );
      }

      console.log(
        "[APP DEBUG] Interview finalized successfully:",
        data.final_result
      );

      await cleanupLiveKit();

      setShowStopModal(false);
      setResult(data.final_result);
      setScreen("result");
    } catch (err) {
      console.error(
        "[APP DEBUG] Finalize interview error:",
        err
      );

      setError(err.message);
      setShowStopModal(false);
    } finally {
      setEndingInterview(false);
      setLoading(false);
    }
  };

  // ---------------------------------------------------------------------------
  // New interview
  // ---------------------------------------------------------------------------

  const startNewInterview = async () => {
    await cleanupLiveKit();

    setScreen("setup");

    setCvFile(null);
    setJdFile(null);

    setSessionId("");

    setQuestion("");
    setTopic("");
    setDifficulty("");

    setInterviewStage("");
    setQuestionType("");
    setQuestionId("");
    setParentQuestionId("");
    setQuestionIndex(0);
    setFollowUpCount(0);

    setAnswer("");
    setQuestionNumber(1);

    setResult(null);
    setError("");

    setShowStopModal(false);
    setEndingInterview(false);

    processingAnswerRef.current = false;

    console.log(
      "[APP DEBUG] Ready for a new interview."
    );
  };

  // ---------------------------------------------------------------------------
  // Scroll reset
  // ---------------------------------------------------------------------------

  useEffect(() => {
    if (mainRef.current) {
      mainRef.current.scrollTop = 0;
    }
  }, [screen]);

  // ---------------------------------------------------------------------------
  // Cleanup on component unmount
  // ---------------------------------------------------------------------------

  useEffect(() => {
    return () => {
      cleanupLiveKit();
    };
  }, []);

  // ---------------------------------------------------------------------------
  // UI helpers
  // ---------------------------------------------------------------------------

  const isIntroduction =
    interviewStage === "introduction" ||
    questionType === "introduction";

  const isFollowUp =
    questionType === "follow_up";

  const displayedQuestionNumber =
    questionType === "primary"
      ? questionNumber
      : questionNumber;

  const questionLabel = isIntroduction
    ? "INTRODUCTION"
    : isFollowUp
      ? `FOLLOW-UP ${followUpCount}`
      : `QUESTION ${displayedQuestionNumber}`;

  return (
    <div className="app">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />

      {/* ------------------------------------------------------------------ */}
      {/* Header */}
      {/* ------------------------------------------------------------------ */}

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <span />
            <span />
            <span />
          </div>

          <div>
            <strong>Intervue AI</strong>
            <small>Intelligent interview studio</small>
          </div>
        </div>

        <div className="header-actions">
          {screen === "interview" && (
            <>
              <div className="live-pill">
                <i />
                {voiceConnected
                  ? "Live session"
                  : "Connecting..."}
              </div>

              <button
                className="end-session-button"
                type="button"
                onClick={requestStopInterview}
                disabled={endingInterview}
                aria-label="End interview"
              >
                <span>■</span>

                {endingInterview
                  ? "Ending..."
                  : "End interview"}
              </button>
            </>
          )}

          <button
            className="theme-toggle"
            type="button"
            onClick={toggleTheme}
            aria-label={`Switch to ${
              theme === "dark" ? "light" : "dark"
            } theme`}
          >
            <span className="theme-icon">
              {theme === "dark" ? "☀" : "☾"}
            </span>

            <span className="theme-label">
              {theme === "dark" ? "Light" : "Dark"}
            </span>
          </button>
        </div>
      </header>

      {/* ------------------------------------------------------------------ */}
      {/* Main */}
      {/* ------------------------------------------------------------------ */}

      <main ref={mainRef} className="main-container">
        {error && (
          <div className="error-message">
            <span>!</span>
            {error}
          </div>
        )}

        {/* ================================================================ */}
        {/* SETUP SCREEN */}
        {/* ================================================================ */}

        {screen === "setup" && (
          <section className="setup-page">
            <div className="setup-copy">
              <div className="eyebrow">
                <span className="eyebrow-dot" />
                AI INTERVIEW STUDIO
              </div>

              <h1>
                Meet your next
                <em> interviewer.</em>
              </h1>

              <p>
                A personalized interview experience built
                around the role, your CV, and the skills that
                actually matter.
              </p>

              <div className="trust-row">
                <span>✦ Personalized</span>
                <span>◉ Adaptive</span>
                <span>⌁ Voice-ready</span>
              </div>
            </div>

            <div className="setup-panel">
              <div className="panel-heading">
                <div>
                  <span className="panel-kicker">
                    SESSION SETUP
                  </span>

                  <h2>Bring your documents</h2>
                </div>

                <div className="step-count">
                  01 / 02
                </div>
              </div>

              <div className="upload-grid">
                {/* CV */}
                <label
                  className={`upload-card ${
                    cvFile ? "selected" : ""
                  }`}
                >
                  <input
                    type="file"
                    accept="application/pdf"
                    onChange={(event) =>
                      setCvFile(
                        event.target.files?.[0] || null
                      )
                    }
                  />

                  <div className="upload-top">
                    <div className="file-icon">
                      CV
                    </div>

                    <span className="upload-arrow">
                      ↗
                    </span>
                  </div>

                  <div>
                    <h3>Candidate CV</h3>
                    <p>
                      PDF · Your latest resume
                    </p>
                  </div>

                  <div className="file-status">
                    {cvFile ? (
                      <>
                        <b>✓</b>
                        <span>{cvFile.name}</span>
                      </>
                    ) : (
                      <span>
                        Drop or choose file
                      </span>
                    )}
                  </div>
                </label>

                {/* JD */}
                <label
                  className={`upload-card ${
                    jdFile ? "selected" : ""
                  }`}
                >
                  <input
                    type="file"
                    accept="application/pdf"
                    onChange={(event) =>
                      setJdFile(
                        event.target.files?.[0] || null
                      )
                    }
                  />

                  <div className="upload-top">
                    <div className="file-icon jd">
                      JD
                    </div>

                    <span className="upload-arrow">
                      ↗
                    </span>
                  </div>

                  <div>
                    <h3>Job Description</h3>
                    <p>
                      PDF · Role requirements
                    </p>
                  </div>

                  <div className="file-status">
                    {jdFile ? (
                      <>
                        <b>✓</b>
                        <span>{jdFile.name}</span>
                      </>
                    ) : (
                      <span>
                        Drop or choose file
                      </span>
                    )}
                  </div>
                </label>
              </div>

              <div className="setup-footer">
                <div className="privacy-note">
                  <span>⌾</span>

                  <span>
                    Documents stay private and are used to
                    personalize your session.
                  </span>
                </div>

                <button
                  className="primary-button"
                  onClick={startInterview}
                  disabled={loading}
                >
                  {loading
                    ? "Preparing..."
                    : "Enter Interview"}

                  {!loading && <span>→</span>}
                </button>
              </div>
            </div>

            <div className="future-note">
              <span className="voice-orb mini">
                <i />
              </span>

              <div>
                <strong>
                  Designed for natural conversation
                </strong>

                <span>
                  The interview UI is voice-first. Text
                  answer mode remains available while the
                  voice layer is connected.
                </span>
              </div>
            </div>
          </section>
        )}

        {/* ================================================================ */}
        {/* INTERVIEW SCREEN */}
        {/* ================================================================ */}

        {screen === "interview" && (
          <section className="interview-page">
            <div className="session-top">
              <div>
                <span className="panel-kicker">
                  AI INTERVIEWER
                </span>

                <h1>
                  {isIntroduction
                    ? "Let's get to know you."
                    : "Let's talk about your experience."}
                </h1>
              </div>

              <div className="session-meta">
                {topic && <span>{topic}</span>}

                {difficulty && (
                  <span>{difficulty}</span>
                )}
              </div>
            </div>

            <div className="voice-stage">
              <div className="stage-glow" />

              <div className="voice-orb">
                <div className="orb-ring ring-one" />
                <div className="orb-ring ring-two" />

                <div className="orb-core">
                  <span />
                  <span />
                  <span />
                </div>
              </div>

              <div className="speaking-state">
                <span className="state-dot" />

                {loading
                  ? "Thinking..."
                  : interviewerSpeaking
                    ? "Interviewer is speaking"
                    : voiceConnected
                      ? "Interviewer is listening"
                      : "Connecting voice..."}
              </div>

              <div className="wave">
                {[
                  10, 18, 30, 22, 42, 26, 50,
                  32, 44, 20, 36, 15, 28,
                ].map((height, index) => (
                  <i
                    key={index}
                    style={{
                      height: `${height}px`,
                    }}
                  />
                ))}
              </div>

              <div className="question-number">
                {questionLabel}
              </div>

              <p className="voice-question">
                {question}
              </p>

              {/* Show follow-up context without exposing hidden evaluation data. */}
              {isFollowUp && (
                <div className="follow-up-note">
                  Follow-up question
                </div>
              )}

              <div className="voice-controls">
                <button
                  className={`mic-button ${
                    micEnabled
                      ? "mic-active"
                      : ""
                  }`}
                  type="button"
                  aria-label={
                    micEnabled
                      ? "Mute microphone"
                      : "Enable microphone"
                  }
                  onClick={toggleMicrophone}
                  disabled={endingInterview}
                >
                  <span>
                    {micEnabled ? "⌁" : "×"}
                  </span>
                </button>

                <div>
                  <strong>
                    {micEnabled
                      ? "Microphone connected"
                      : "Microphone muted"}
                  </strong>

                  <small>
                    {voiceConnected
                      ? "Voice conversation is connected"
                      : "Connecting to voice interviewer..."}
                  </small>
                </div>
              </div>

              <button
                className="stop-interview-button"
                type="button"
                onClick={requestStopInterview}
                disabled={endingInterview}
              >
                <span>■</span>

                {endingInterview
                  ? "Ending interview..."
                  : "Stop Interview"}
              </button>
            </div>

            {/* Text fallback remains available for V1 testing. */}
            <details className="text-fallback">
              <summary>
                Use text answer for now
              </summary>

              <div className="fallback-body">
                <textarea
                  value={answer}
                  onChange={(event) =>
                    setAnswer(event.target.value)
                  }
                  placeholder="Type your answer here..."
                  rows={5}
                  disabled={
                    loading ||
                    endingInterview
                  }
                />

                <button
                  className="primary-button"
                  onClick={submitAnswer}
                  disabled={
                    loading ||
                    endingInterview
                  }
                >
                  {loading
                    ? "Evaluating..."
                    : "Send Answer"}

                  {!loading && <span>→</span>}
                </button>
              </div>
            </details>

            <div className="interview-footnote">
              <span>SPACE</span>

              Speak naturally. Take a moment before
              answering.
            </div>
          </section>
        )}

        {/* ================================================================ */}
        {/* RESULT SCREEN */}
        {/* ================================================================ */}

        {screen === "result" && result && (
          <section className="result-page">
            <div className="result-hero">
              <div className="completion-icon">
                ✓
              </div>

              <span className="eyebrow">
                INTERVIEW REPORT
              </span>

              <h1>
                Your interview report.
              </h1>

              <p>
                Your assessment is based on the answers
                evaluated during this interview.
              </p>
            </div>

            <div className="score-layout">
              <div className="score-card">
                <span>
                  OVERALL SCORE
                </span>

                <strong>
                  {result.overall_score}
                  <small>/10</small>
                </strong>

                <div className="score-line">
                  <i
                    style={{
                      width: `${Math.min(
                        Number(
                          result.overall_score
                        ) * 10,
                        100
                      )}%`,
                    }}
                  />
                </div>
              </div>

              <div className="recommendation-card">
                <span>
                  RECOMMENDATION
                </span>

                <strong>
                  {result.recommendation}
                </strong>

                <p>
                  Based on your overall interview
                  performance.
                </p>
              </div>
            </div>

            <div className="result-grid">
              <div className="result-section">
                <div className="result-section-title">
                  <span>+</span>
                  <h3>
                    What stood out
                  </h3>
                </div>

                {result.strengths?.length ? (
                  <ul>
                    {result.strengths.map(
                      (item, index) => (
                        <li key={index}>
                          {item}
                        </li>
                      )
                    )}
                  </ul>
                ) : (
                  <p>
                    No strengths recorded.
                  </p>
                )}
              </div>

              <div className="result-section">
                <div className="result-section-title">
                  <span>↗</span>

                  <h3>
                    Where to improve
                  </h3>
                </div>

                {result.weaknesses?.length ? (
                  <ul>
                    {result.weaknesses.map(
                      (item, index) => (
                        <li key={index}>
                          {item}
                        </li>
                      )
                    )}
                  </ul>
                ) : (
                  <p>
                    No improvement areas recorded.
                  </p>
                )}
              </div>
            </div>

            <button
              className="secondary-button"
              onClick={startNewInterview}
            >
              Start another interview
              <span>↗</span>
            </button>
          </section>
        )}
      </main>

      {/* ------------------------------------------------------------------ */}
      {/* Footer */}
      {/* ------------------------------------------------------------------ */}

      <footer className="footer">
        <span>INTERVUE AI</span>
        <span>
          Private · Personalized · Adaptive
        </span>
      </footer>

      {/* ------------------------------------------------------------------ */}
      {/* Stop Interview Modal */}
      {/* ------------------------------------------------------------------ */}

      {showStopModal && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (
              event.target ===
              event.currentTarget
            ) {
              setShowStopModal(false);
            }
          }}
        >
          <div
            className="stop-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="stop-modal-title"
          >
            <div className="modal-icon">
              !
            </div>

            <span className="panel-kicker">
              END SESSION
            </span>

            <h2 id="stop-modal-title">
              End this interview?
            </h2>

            <p>
              Your current interview will be finalized
              and a report will be generated from the
              answers evaluated so far.
            </p>

            <div className="modal-actions">
              <button
                className="modal-cancel-button"
                type="button"
                onClick={() =>
                  setShowStopModal(false)
                }
                disabled={endingInterview}
              >
                Cancel
              </button>

              <button
                className="modal-end-button"
                type="button"
                onClick={confirmStopInterview}
                disabled={endingInterview}
              >
                {endingInterview
                  ? "Finalizing..."
                  : "End Interview"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
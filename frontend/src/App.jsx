import { useEffect, useRef, useState } from "react";
import {
  Room,
  RoomEvent,
  Track,
} from "livekit-client";
import "./index.css";

const API_URL = "/api";


function App() {
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem("intervue-theme") || "dark";
  });

  const [screen, setScreen] = useState("setup");

  const [cvFile, setCvFile] = useState(null);
  const [jdFile, setJdFile] = useState(null);

  const [sessionId, setSessionId] = useState("");
  const turnIdRef = useRef("");
  const sessionTokenRef = useRef("");
  const sessionHeaders = () => ({ Authorization: `Bearer ${sessionTokenRef.current}` });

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
  const [totalQuestions, setTotalQuestions] = useState(0);
  const [isFinalQuestion, setIsFinalQuestion] = useState(false);
  const [preparingFeedback, setPreparingFeedback] = useState(false);
  const [reviewingAnswer, setReviewingAnswer] = useState(false);

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [endingInterview, setEndingInterview] = useState(false);
  const [showStopModal, setShowStopModal] = useState(false);
  const [error, setError] = useState("");

  const [voiceAvailable, setVoiceAvailable] = useState(false);
  const [voiceConnected, setVoiceConnected] = useState(false);
  const [micEnabled, setMicEnabled] = useState(false);
  const [interviewerSpeaking, setInterviewerSpeaking] = useState(false);

  const roomRef = useRef(null);
  const audioElementsRef = useRef([]);
  const mainRef = useRef(null);

  // Prevent multiple answer requests from being sent at the same time.
  const processingAnswerRef = useRef(false);
  const submissionVersion = useRef(0);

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

    const turnId = data.current_turn_id || "";
    if (turnId !== turnIdRef.current) {
      turnIdRef.current = turnId;
      setAnswer("");
    }
    setReviewingAnswer(Boolean(data.reviewing_answer));
    setTotalQuestions(data.total_questions || 0);
    setIsFinalQuestion(Boolean(data.is_final_question));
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
    if (["primary", "follow_up"].includes(data.current_question_type)) {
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
        `${API_URL}/livekit/token?room=${encodeURIComponent(roomName)}`,
        { headers: sessionHeaders() }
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
        if (roomRef.current === room) roomRef.current = null;
        console.log("[APP DEBUG] LiveKit disconnected.");

        setVoiceConnected(false);
        setMicEnabled(false);
        setInterviewerSpeaking(false);
      });

      await room.connect(data.server_url, data.token);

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

    const formData = new FormData();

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

      console.log("[APP DEBUG] Starting interview.");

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

      sessionTokenRef.current = data.session_token;
      setVoiceAvailable(data.voice_available);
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
      if (data.voice_available) {
        setTimeout(() => connectToLiveKit(data.session_id), 300);
      }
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
    submissionVersion.current += 1;

    const formData = new FormData();
    formData.append("answer", answer);
    formData.append("turn_id", turnIdRef.current);

    try {
      setLoading(true);

      console.log(
        `[APP DEBUG] Submitting text answer for ${sessionId}.`
      );

      const response = await fetch(
        `${API_URL}/interview/${sessionId}/answer`,
        {
          method: "POST",
          headers: sessionHeaders(),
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
          headers: sessionHeaders(),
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

      console.log("[APP DEBUG] Interview finalized successfully.");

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
  // Sync questions and completion when the voice agent submits an answer.
  useEffect(() => {
    if (screen !== "interview" || !sessionId) return;

    const controller = new AbortController();
    let timer;
    let closingSince;
    const sync = async () => {
      const version = submissionVersion.current;
      try {
        const response = await fetch(
          `${API_URL}/interview/${sessionId}`,
          { signal: controller.signal, headers: sessionHeaders() }
        );
        if (!response.ok) return;
        const data = await readResponse(response);
        if (controller.signal.aborted || processingAnswerRef.current ||
            version !== submissionVersion.current) return;
        if (data.interview_status === "completed") {
          if (data.closing_audio_pending && roomRef.current) {
            closingSince ??= Date.now();
            if (Date.now() - closingSince < 15000) {
              setPreparingFeedback(true);
              return;
            }
          }
          setPreparingFeedback(false);
          setResult(data.final_result);
          setScreen("result");
          await cleanupLiveKit();
        } else {
          applyInterviewState(data);
        }
      } catch (err) {
        if (!controller.signal.aborted) console.warn("Interview sync failed", err);
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(sync, 1500);
      }
    };
    timer = setTimeout(sync, 1500);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [screen, sessionId]);

  // New interview
  // ---------------------------------------------------------------------------

  const startNewInterview = async () => {
    await cleanupLiveKit();

    setScreen("setup");
    setPreparingFeedback(false);
    setTotalQuestions(0);
    setIsFinalQuestion(false);

    setCvFile(null);
    setJdFile(null);

    setSessionId("");
    sessionTokenRef.current = "";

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

  const questionProgress = totalQuestions
    ? "Question " + questionNumber + " of " + totalQuestions
    : "Question " + questionNumber;
  const questionLabel = isIntroduction
    ? "Introduction"
    : isFollowUp
      ? questionProgress + " · Follow-up " + followUpCount
      : questionProgress + (isFinalQuestion ? " · Final question" : "");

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
                {!voiceAvailable ? "Text interview" : voiceConnected ? "Live session" : "Voice disconnected"}
              </div>

              <button
                className="end-session-button"
                type="button"
                onClick={requestStopInterview}
                disabled={endingInterview || preparingFeedback}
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

        {screen === "interview" && preparingFeedback && (
          <section className="result-page" role="status">
            <div className="result-hero"><h1>Preparing your feedback…</h1></div>
          </section>
        )}

        {screen === "interview" && !preparingFeedback && (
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

                {loading || reviewingAnswer
                  ? "Reviewing your answer…"
                  : interviewerSpeaking
                    ? "Interviewer is speaking"
                    : voiceConnected
                      ? "Listening…"
                      : voiceAvailable ? "Voice disconnected" : "Type your answer below"}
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

              {voiceAvailable && <div className="voice-controls">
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
              </div>}

            </div>

            {/* Text fallback remains available for V1 testing. */}
            <details className="text-fallback" open={!voiceAvailable || undefined}>
              <summary>
                {voiceAvailable ? "Use text answer for now" : "Text answer"}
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

            {voiceAvailable && <div className="interview-footnote">
              <span>SPACE</span>

              Speak naturally. Take a moment before
              answering.
            </div>}
          </section>
        )}

        {/* ================================================================ */}
        {/* RESULT SCREEN */}
        {/* ================================================================ */}

        {screen === "result" && result && (
          <section className="result-page">
            <header className="result-hero">
              <h1>Interview report</h1>
              {result.evaluation_mode === "mock" && <p>Sample scoring is on.</p>}
            </header>

            <div className="score-card">
              <span>{result.evaluation_mode === "mock" ? "PRACTICE SCORE" : "KPI SCORE"}</span>
              <strong>
                {result.overall_score ?? "No score"}
                {result.overall_score != null && <small>/10</small>}
              </strong>
              <p>{result.questions_answered} of {result.total_questions} primary questions answered</p>
            </div>

            <section className="result-section">
              <h2>Why this score</h2>
              {result.score_basis && <p>{result.score_basis}</p>}
              {result.kpi_scores && (
                <p>
                  Technical accuracy {result.kpi_scores.correctness}/4 · Criteria coverage {result.kpi_scores.criteria_coverage}/3
                  {" · Relevance "}{result.kpi_scores.relevance}/{result.kpi_scores.confidence == null ? 2 : 1}
                  {" · Explanation "}{result.kpi_scores.explanation}/1
                  {result.kpi_scores.confidence != null && (
                    <> · Confidence {result.kpi_scores.confidence}/1</>
                  )}
                </p>
              )}
              <ul>
                {(result.score_reasons?.length ? result.score_reasons : result.strengths || [])
                  .map((reason) => <li key={reason}>{reason}</li>)}
              </ul>
            </section>

            <section className="result-section">
              <h2>What to improve</h2>
              {(result.improvement_steps?.length || result.weaknesses?.length) ? (
                <ul>
                  {(result.improvement_steps?.length ? result.improvement_steps : result.weaknesses)
                    .map((step) => <li key={step}>{step}</li>)}
                </ul>
              ) : <p>Complete more questions to get targeted feedback.</p>}
            </section>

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
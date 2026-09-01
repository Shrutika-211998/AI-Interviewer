import { useState } from "react";
import "./index.css";

const API_URL = "/api";

function App() {
  const [screen, setScreen] = useState("setup");

  const [cvFile, setCvFile] = useState(null);
  const [jdFile, setJdFile] = useState(null);

  const [sessionId, setSessionId] = useState("");
  const [question, setQuestion] = useState("");
  const [topic, setTopic] = useState("");
  const [difficulty, setDifficulty] = useState("");

  const [answer, setAnswer] = useState("");
  const [questionNumber, setQuestionNumber] = useState(1);

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const startInterview = async () => {
    setError("");

    if (!cvFile || !jdFile) {
      setError("Please upload both your CV and Job Description.");
      return;
    }

    const newSessionId = `session-${Date.now()}`;

    const formData = new FormData();

    formData.append("session_id", newSessionId);

    // Internal interview configuration.
    // These values are not shown to the candidate.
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

      const response = await fetch(
        `${API_URL}/interview/start`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to start the interview."
        );
      }

      setSessionId(data.session_id);
      setQuestion(data.current_question);
      setTopic(data.current_topic);
      setDifficulty(data.current_difficulty);
      setQuestionNumber(1);
      setAnswer("");

      setScreen("interview");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const submitAnswer = async () => {
    setError("");

    if (!answer.trim()) {
      setError("Please enter an answer before submitting.");
      return;
    }

    const formData = new FormData();
    formData.append("answer", answer);

    try {
      setLoading(true);

      const response = await fetch(
        `${API_URL}/interview/${sessionId}/answer`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail ||
            data.message ||
            "Unable to submit the answer."
        );
      }

      if (data.interview_status === "completed") {
        setResult(data.final_result);
        setScreen("result");
        return;
      }

      setQuestion(data.current_question);
      setTopic(data.current_topic);
      setDifficulty(data.current_difficulty);

      setQuestionNumber((current) => current + 1);
      setAnswer("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const startNewInterview = () => {
    setScreen("setup");

    setCvFile(null);
    setJdFile(null);

    setSessionId("");
    setQuestion("");
    setTopic("");
    setDifficulty("");

    setAnswer("");
    setQuestionNumber(1);

    setResult(null);
    setError("");
  };

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">AI</div>

          <div>
            <h1>AI Interview System</h1>
            <p>Intelligent technical interviews</p>
          </div>
        </div>

        {screen === "interview" && (
          <div className="status-pill">
            Interview in progress
          </div>
        )}
      </header>

      <main className="main-container">
        {error && (
          <div className="error-message">
            <span>!</span>
            {error}
          </div>
        )}

        {/* --------------------------------------------
            SETUP SCREEN
        --------------------------------------------- */}

        {screen === "setup" && (
          <section className="setup-page">
            <div className="hero">
              <span className="eyebrow">
                AI-POWERED INTERVIEW
              </span>

              <h2>
                Let's begin your
                <br />
                <span>technical interview.</span>
              </h2>

              <p>
                Upload your CV and the job description.
                Our system will create a personalized
                interview based on the role and your
                background.
              </p>
            </div>

            <div className="upload-grid">
              <label className="upload-card">
                <div className="upload-icon">CV</div>

                <div className="upload-content">
                  <h3>Candidate CV</h3>

                  <p>
                    Upload your latest CV in PDF format.
                  </p>

                  {cvFile ? (
                    <div className="selected-file">
                      <span>✓</span>
                      <span>{cvFile.name}</span>
                    </div>
                  ) : (
                    <span className="choose-text">
                      Choose PDF
                    </span>
                  )}
                </div>

                <input
                  type="file"
                  accept="application/pdf"
                  onChange={(event) =>
                    setCvFile(
                      event.target.files?.[0] || null
                    )
                  }
                />
              </label>

              <label className="upload-card">
                <div className="upload-icon">JD</div>

                <div className="upload-content">
                  <h3>Job Description</h3>

                  <p>
                    Upload the job description for the
                    position.
                  </p>

                  {jdFile ? (
                    <div className="selected-file">
                      <span>✓</span>
                      <span>{jdFile.name}</span>
                    </div>
                  ) : (
                    <span className="choose-text">
                      Choose PDF
                    </span>
                  )}
                </div>

                <input
                  type="file"
                  accept="application/pdf"
                  onChange={(event) =>
                    setJdFile(
                      event.target.files?.[0] || null
                    )
                  }
                />
              </label>
            </div>

            <div className="privacy-note">
              <span>🔒</span>
              <span>
                Your documents are used only to personalize
                this interview.
              </span>
            </div>

            <button
              className="primary-button start-button"
              onClick={startInterview}
              disabled={loading}
            >
              {loading
                ? "Preparing Interview..."
                : "Start Interview"}
              {!loading && <span>→</span>}
            </button>
          </section>
        )}

        {/* --------------------------------------------
            INTERVIEW SCREEN
        --------------------------------------------- */}

        {screen === "interview" && (
          <section className="interview-page">
            <div className="interview-header">
              <div>
                <span className="question-label">
                  QUESTION {questionNumber}
                </span>

                <div className="topic-row">
                  <h2>{topic}</h2>

                  <span className="difficulty">
                    {difficulty}
                  </span>
                </div>
              </div>
            </div>

            <div className="question-card">
              <span className="question-label">
                INTERVIEW QUESTION
              </span>

              <h3>{question}</h3>
            </div>

            <div className="answer-card">
              <label htmlFor="candidate-answer">
                Your answer
              </label>

              <textarea
                id="candidate-answer"
                value={answer}
                onChange={(event) =>
                  setAnswer(event.target.value)
                }
                placeholder="Type your answer here..."
                rows={9}
                disabled={loading}
              />

              <div className="answer-actions">
                <span>
                  Take your time and explain your reasoning
                  clearly.
                </span>

                <button
                  className="primary-button"
                  onClick={submitAnswer}
                  disabled={loading}
                >
                  {loading
                    ? "Evaluating..."
                    : "Submit Answer"}
                  {!loading && <span>→</span>}
                </button>
              </div>
            </div>
          </section>
        )}

        {/* --------------------------------------------
            RESULT SCREEN
        --------------------------------------------- */}

        {screen === "result" && result && (
          <section className="result-page">
            <div className="result-heading">
              <div className="completion-icon">✓</div>

              <span className="eyebrow">
                INTERVIEW COMPLETE
              </span>

              <h2>Your interview is complete.</h2>

              <p>
                Here is the overall assessment from your
                interview.
              </p>
            </div>

            <div className="score-card">
              <span>OVERALL SCORE</span>

              <div className="score">
                {result.overall_score}
                <small>/10</small>
              </div>
            </div>

            <div className="recommendation-card">
              <span>RECOMMENDATION</span>

              <strong>
                {result.recommendation}
              </strong>
            </div>

            <div className="result-grid">
              <div className="result-section">
                <div className="result-section-title">
                  <span className="section-dot">
                    +
                  </span>

                  <h3>Strengths</h3>
                </div>

                {result.strengths?.length ? (
                  <ul>
                    {result.strengths.map(
                      (strength, index) => (
                        <li key={index}>
                          {strength}
                        </li>
                      )
                    )}
                  </ul>
                ) : (
                  <p>No strengths recorded.</p>
                )}
              </div>

              <div className="result-section">
                <div className="result-section-title">
                  <span className="section-dot">
                    ↑
                  </span>

                  <h3>Areas to Improve</h3>
                </div>

                {result.weaknesses?.length ? (
                  <ul>
                    {result.weaknesses.map(
                      (weakness, index) => (
                        <li key={index}>
                          {weakness}
                        </li>
                      )
                    )}
                  </ul>
                ) : (
                  <p>No improvement areas recorded.</p>
                )}
              </div>
            </div>

            <button
              className="secondary-button"
              onClick={startNewInterview}
            >
              Start New Interview
            </button>
          </section>
        )}
      </main>

      <footer className="footer">
        AI Interview System
      </footer>
    </div>
  );
}

export default App;
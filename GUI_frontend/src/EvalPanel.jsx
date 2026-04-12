import { useEffect, useRef, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

function EvalPanel() {
  const [suites, setSuites] = useState([]);
  const [suitesLoading, setSuitesLoading] = useState(true);
  const [suitesError, setSuitesError] = useState(null);

  const [evalMode, setEvalMode] = useState("suites"); // "suites" | "datasets"
  const [selectedSuites, setSelectedSuites] = useState(new Set());
  const [sampleSize, setSampleSize] = useState(100);

  // "idle" | "running" | "complete" | "error"
  const [runState, setRunState] = useState("idle");
  const [progress, setProgress] = useState({ done: 0, total: 0, percent: 0 });
  const [metrics, setMetrics] = useState(null);
  const [runId, setRunId] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);

  const abortRef = useRef(null);

  // Cancel stream on unmount
  useEffect(() => () => abortRef.current?.abort(), []);

  // Load available suites on mount
  useEffect(() => {
    fetch(`${API_BASE}/eval/suites`)
      .then((r) => r.json())
      .then((data) => {
        setSuites(data.suites || []);
        setSuitesLoading(false);
      })
      .catch(() => {
        setSuitesError("Could not load suites.");
        setSuitesLoading(false);
      });
  }, []);

  const switchMode = (mode) => {
    setEvalMode(mode);
    if (mode === "datasets") setSelectedSuites(new Set());
  };

  const toggleSuite = (name) => {
    setSelectedSuites((prev) => {
      const next = new Set(prev);
      next.has(name) ? next.delete(name) : next.add(name);
      return next;
    });
  };

  const startEval = async () => {
    if (runState === "running") return;
    setRunState("running");
    setProgress({ done: 0, total: 0, percent: 0 });
    setMetrics(null);
    setRunId(null);
    setErrorMsg(null);

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      const res = await fetch(`${API_BASE}/eval/start`, {
        method: "POST",
        signal: ctrl.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          suites: evalMode === "suites" ? [...selectedSuites] : [],
          sample_size: evalMode === "datasets" ? sampleSize : 100,
          seed: 42,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        setErrorMsg(err.detail || "Request failed");
        setRunState("error");
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop(); // keep incomplete trailing frame

        for (const frame of frames) {
          if (!frame.startsWith("data: ")) continue;
          const event = JSON.parse(frame.slice(6));

          if (event.type === "progress") {
            setProgress({ done: event.done, total: event.total, percent: event.percent });
          } else if (event.type === "complete") {
            setMetrics(event.metrics);
            setRunId(event.run_id);
            setRunState("complete");
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        setRunState("idle");
        return;
      }
      setErrorMsg(err.message);
      setRunState("error");
    }
  };

  const cancelEval = () => {
    abortRef.current?.abort();
  };

  const downloadCsv = () => {
    window.open(`${API_BASE}/eval/download/${runId}`, "_blank");
  };

  return (
    <section className="card evalCard">
      <h2>Evaluation Suite</h2>

      <div className="evalControls">
        {/* Mode toggle */}
        <div className="evalModeToggle">
          <button
            className={`evalModeBtn${evalMode === "suites" ? " active" : ""}`}
            onClick={() => switchMode("suites")}
            disabled={runState === "running"}
          >
            Benchmark Suites
          </button>
          <button
            className={`evalModeBtn${evalMode === "datasets" ? " active" : ""}`}
            onClick={() => switchMode("datasets")}
            disabled={runState === "running"}
          >
            Dataset Evaluation
          </button>
        </div>

        {/* Suite selection */}
        {evalMode === "suites" && (
          <div>
            <label>Select Suites</label>
            <div className="evalSuiteGrid">
              {suitesLoading && <span className="muted">Loading suites...</span>}
              {suitesError && <span className="evalError">{suitesError}</span>}
              {suites.map((name) => (
                <label key={name} className="evalSuiteLabel">
                  <input
                    type="checkbox"
                    className="evalCheckbox"
                    checked={selectedSuites.has(name)}
                    onChange={() => toggleSuite(name)}
                    disabled={runState === "running"}
                  />
                  <span>{name.replace(/_/g, " ")}</span>
                </label>
              ))}
            </div>
          </div>
        )}

        {/* Sample size — only for dataset evaluation */}
        {evalMode === "datasets" && (
          <div className="evalSampleRow">
            <label>Sample size per dataset</label>
            <input
              type="number"
              min={1}
              max={1000}
              value={sampleSize}
              onChange={(e) => setSampleSize(Number(e.target.value))}
              disabled={runState === "running"}
            />
          </div>
        )}

        {/* Start / Cancel */}
        <button
          className="primaryBtn"
          onClick={runState === "running" ? cancelEval : startEval}
          disabled={runState !== "running" && evalMode === "suites" && selectedSuites.size === 0}
        >
          {runState === "running" ? "Cancel" : "Start Evaluation"}
        </button>
      </div>

      {/* Progress bar */}
      {(runState === "running" || runState === "complete") && (
        <div className="evalProgressSection">
          <div className="evalProgressHeader">
            <span className="muted">Progress</span>
            <span className="evalCounter">
              {progress.done} / {progress.total} tests
            </span>
          </div>
          <div className="meter">
            <div
              className="meterFill"
              style={{ width: `${progress.percent}%`, transition: "width 0.3s ease" }}
            />
          </div>
          <div className="muted evalPercent">{progress.percent.toFixed(1)}%</div>
        </div>
      )}

      {/* Error */}
      {runState === "error" && errorMsg && (
        <div className="evalError evalErrorBlock">{errorMsg}</div>
      )}

      {/* Metrics */}
      {runState === "complete" && metrics && (
        <>
          <div className="evalMetricsHeader">
            <span className="muted">Evaluation Results</span>
          </div>
          <div className="stats evalMetricsGrid">
            <div className="statCard">
              <span>F1 Score</span>
              <strong>{metrics.f1.toFixed(3)}</strong>
            </div>
            <div className="statCard">
              <span>Precision</span>
              <strong>{metrics.precision.toFixed(3)}</strong>
            </div>
            <div className="statCard">
              <span>Recall</span>
              <strong>{metrics.recall.toFixed(3)}</strong>
            </div>
            <div className="statCard">
              <span>Detection Rate</span>
              <strong>{metrics.detection_rate.toFixed(3)}</strong>
            </div>
            <div className="statCard">
              <span>False Positive Rate</span>
              <strong>{metrics.false_positive_rate.toFixed(3)}</strong>
            </div>
            <div className="statCard">
              <span>Total Cases</span>
              <strong>{metrics.total_cases}</strong>
            </div>
          </div>
          <button className="evalDownloadBtn" onClick={downloadCsv}>
            Download CSV
          </button>
        </>
      )}
    </section>
  );
}

export default EvalPanel;

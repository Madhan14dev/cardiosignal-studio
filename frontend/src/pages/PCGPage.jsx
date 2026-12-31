import { useState } from "react";
import Loader from "../components/Loader";
import { predictPCG } from "../api/medicalApi";

export default function PCGPage() {
    const [file, setFile] = useState(null);
    const [audioUrl, setAudioUrl] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    async function handlePredict() {
        if (!file) return;
        setLoading(true);
        setError(null);
        setResult(null);

        try {
            const data = await predictPCG(file);
            setResult(data);
        } catch (err) {
            setError(err.response?.data?.detail || "Inference failed. Please check the server.");
        } finally {
            setLoading(false);
        }
    }

    function handleFileChange(e) {
        const uploaded = e.target.files[0];
        if (uploaded) {
            setFile(uploaded);
            setAudioUrl(URL.createObjectURL(uploaded));
            setResult(null);
            setError(null);
        }
    }

    const fileExt = file ? file.name.split('.').pop().toUpperCase() : null;

    return (
        <>
            <header className="page-header">
                <h1 className="page-title">
                    PCG <span className="page-title-accent">Classification</span>
                </h1>
                <p className="page-subtitle">Upload a Phonocardiogram audio file (.wav) to detect cardiac abnormalities.</p>
            </header>

            <div className="two-col">
                {/* Left — Input */}
                <div className="card">
                    <div className="card-header">
                        <span className="card-title">Audio Input</span>
                    </div>
                    <div className="card-body">
                        <div className="upload-zone">
                            <div className="upload-zone-icon">
                                <svg viewBox="0 0 24 24">
                                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                                    <polyline points="17 8 12 3 7 8" />
                                    <line x1="12" y1="3" x2="12" y2="15" />
                                </svg>
                            </div>
                            <p className="upload-zone-title"><span>Click to upload</span> or drag and drop</p>
                            <p className="upload-zone-hint">WAV format • Max 10 MB</p>
                            <input type="file" accept=".wav" onChange={handleFileChange} />
                        </div>

                        {file && (
                            <div className="file-badge">
                                <span className="file-badge-name">{file.name}</span>
                                <span className="file-badge-ext">{fileExt}</span>
                            </div>
                        )}

                        {audioUrl && (
                            <div className="audio-container">
                                <audio controls src={audioUrl} />
                            </div>
                        )}

                        <div style={{ marginTop: 20 }}>
                            <button
                                onClick={handlePredict}
                                disabled={!file || loading}
                                className="btn btn-primary btn-lg"
                                style={{ width: "100%" }}
                            >
                                {loading ? (
                                    <>
                                        <svg viewBox="0 0 24 24" style={{ animation: "spin 0.8s linear infinite" }}>
                                            <path d="M21 12a9 9 0 1 1-6.219-8.56" />
                                        </svg>
                                        Analyzing…
                                    </>
                                ) : (
                                    <>
                                        <svg viewBox="0 0 24 24">
                                            <polygon points="5 3 19 12 5 21 5 3" />
                                        </svg>
                                        Run Prediction
                                    </>
                                )}
                            </button>
                        </div>

                        {loading && <Loader />}

                        {error && (
                            <div className="alert alert-error">
                                <span className="alert-icon">✕</span>
                                {error}
                            </div>
                        )}
                    </div>
                </div>

                {/* Right — Results */}
                <div className="card">
                    <div className="card-header">
                        <span className="card-title">Analysis Results</span>
                    </div>
                    <div className="card-body">
                        {!result && !loading && (
                            <div className="empty-state">
                                <div className="empty-state-icon">
                                    <svg viewBox="0 0 24 24">
                                        <circle cx="12" cy="12" r="10" />
                                        <path d="M12 16v-4" />
                                        <path d="M12 8h.01" />
                                    </svg>
                                </div>
                                <p className="empty-state-text">Upload and analyze a PCG file to view classification results.</p>
                            </div>
                        )}

                        {result && (
                            <div style={{ animation: "pageIn 0.4s ease both" }}>
                                <div className="diagnosis-badge">
                                    <div className={`diagnosis-indicator ${result.prediction === "Normal" ? "normal" : "abnormal"}`}>
                                        {result.prediction === "Normal" ? "✓" : "!"}
                                    </div>
                                    <div>
                                        <p className="diagnosis-info-label">Diagnosis</p>
                                        <p className={`diagnosis-info-value ${result.prediction === "Normal" ? "normal" : "abnormal"}`}>
                                            {result.prediction || "Unknown"}
                                        </p>
                                    </div>
                                </div>

                                <div className="metrics-row">
                                    <div className="metric-tile">
                                        <p className="metric-tile-label">Confidence</p>
                                        <p className="metric-tile-value">
                                            {result.confidence ? (result.confidence * 100).toFixed(2) : "N/A"}%
                                        </p>
                                    </div>
                                    <div className="metric-tile">
                                        <p className="metric-tile-label">Inference Time</p>
                                        <p className="metric-tile-value">
                                            {result.inference_time_ms ? result.inference_time_ms.toFixed(1) : "N/A"} ms
                                        </p>
                                    </div>
                                </div>
                            </div>
                        )}
                    </div>
                </div>
            </div>
        </>
    );
}
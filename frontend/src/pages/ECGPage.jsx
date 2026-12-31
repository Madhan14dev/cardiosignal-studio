import { useState } from "react";
import Loader from "../components/Loader";
import ECGPlot from "../components/ECGPlot";
import { segmentECG } from "../api/medicalApi";

export default function ECGPage() {
    const [file, setFile] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    async function handleSegment() {
        if (!file) {
            setError("Please select a file first.");
            return;
        }

        setLoading(true);
        setError(null);
        setResult(null);

        try {
            const data = await segmentECG(file);
            if (!data) throw new Error("Empty response from server");
            setResult(data);
        } catch (err) {
            console.error("Segmentation error:", err);
            setError(err.response?.data?.detail || err.message || "Segmentation failed");
        } finally {
            setLoading(false);
        }
    }

    function handleFileChange(e) {
        const uploaded = e.target.files[0];
        if (uploaded) {
            setFile(uploaded);
            setResult(null);
            setError(null);
        }
    }

    const fileExt = file ? file.name.split('.').pop().toUpperCase() : null;

    return (
        <>
            <header className="page-header">
                <h1 className="page-title">
                    ECG <span className="page-title-accent">Segmentation</span>
                </h1>
                <p className="page-subtitle">Upload ECG data (.tar, .npy) for precise P-QRS-T wave segmentation analysis.</p>
            </header>

            {/* Upload Section */}
            <div className="card" style={{ maxWidth: 680 }}>
                <div className="card-header">
                    <span className="card-title">Data Input</span>
                </div>
                <div className="card-body">
                    <div style={{ display: "flex", gap: 20, alignItems: "flex-start" }}>
                        <div style={{ flex: 1 }}>
                            <div className="upload-zone">
                                <div className="upload-zone-icon">
                                    <svg viewBox="0 0 24 24">
                                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                                        <polyline points="17 8 12 3 7 8" />
                                        <line x1="12" y1="3" x2="12" y2="15" />
                                    </svg>
                                </div>
                                <p className="upload-zone-title"><span>Click to upload</span></p>
                                <p className="upload-zone-hint">.TAR or .NPY files</p>
                                <input type="file" accept=".tar,.npy" onChange={handleFileChange} />
                            </div>

                            {file && (
                                <div className="file-badge">
                                    <span className="file-badge-name">{file.name}</span>
                                    <span className="file-badge-ext">{fileExt}</span>
                                </div>
                            )}
                        </div>

                        <div style={{ width: 200, flexShrink: 0, paddingTop: 8 }}>
                            <button
                                onClick={handleSegment}
                                disabled={!file || loading}
                                className="btn btn-primary btn-lg"
                                style={{ width: "100%" }}
                            >
                                {loading ? (
                                    <>
                                        <svg viewBox="0 0 24 24" style={{ animation: "spin 0.8s linear infinite" }}>
                                            <path d="M21 12a9 9 0 1 1-6.219-8.56" />
                                        </svg>
                                        Processing…
                                    </>
                                ) : (
                                    <>
                                        <svg viewBox="0 0 24 24">
                                            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                                        </svg>
                                        Segment
                                    </>
                                )}
                            </button>
                        </div>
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

            {/* Visualization Section */}
            {result && result.plot_json && (
                <div className="result-panel" style={{ marginTop: 28, animation: "pageIn 0.4s ease both" }}>
                    <div className="result-header">
                        <span className="result-header-title">ECG Visualization</span>
                        <div className="plot-legend">
                            <span className="plot-legend-item"><span className="plot-legend-dot p-wave" /> P-Wave</span>
                            <span className="plot-legend-item"><span className="plot-legend-dot qrs" /> QRS Complex</span>
                            <span className="plot-legend-item"><span className="plot-legend-dot t-wave" /> T-Wave</span>
                        </div>
                    </div>
                    <div className="result-body" style={{ padding: 16 }}>
                        <ECGPlot plotJson={result.plot_json} regions={result.regions} />
                    </div>
                </div>
            )}

            {result && !result.plot_json && (
                <div className="alert alert-warning" style={{ marginTop: 28 }}>
                    <span className="alert-icon">⚠</span>
                    No plot data available for visualization.
                </div>
            )}
        </>
    );
}
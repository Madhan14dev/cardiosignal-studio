import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import Icon from "./Icon";
import SignalPreview from "./SignalPreview";
import { isBrowserDemo, isWalkthrough, loadSavedExample } from "../demo/mode";

function AudioPreview({ file }) {
    const audioRef = useRef(null);

    useEffect(() => {
        const audio = audioRef.current;
        const url = URL.createObjectURL(file);
        audio.src = url;
        return () => {
            audio.removeAttribute("src");
            URL.revokeObjectURL(url);
        };
    }, [file]);

    return <audio className="audio-preview" controls preload="metadata" aria-label="Heart-sound preview" ref={audioRef} />;
}

export default function AnalysisWorkspace({
    kind, title, description, format, accept, action, createExample, analyze, children,
}) {
    const [file, setFile] = useState(null);
    const [result, setResult] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [isExample, setIsExample] = useState(false);
    const icon = kind === "ecg" ? "pulse" : "audio";

    async function runAnalysis(input) {
        setLoading(true);
        setResult(null);
        setError(null);
        try {
            const output = isWalkthrough ? await loadSavedExample(kind) : await analyze(input);
            if (!output) throw new Error("The analysis returned an empty response.");
            setResult(output);
        } catch (failure) {
            const detail = failure.response?.data?.detail;
            const fallback = isWalkthrough ? "The saved example could not be loaded." : "Analysis failed. Check the file or try again.";
            setError(typeof detail === "string" ? detail : (isBrowserDemo && failure.message) || fallback);
        } finally {
            setLoading(false);
        }
    }

    function changeFile(event) {
        const input = event.target.files[0];
        if (!input) return;
        setFile(input);
        setIsExample(false);
        setResult(null);
        setError(null);
        event.target.value = "";
    }

    function runExample() {
        const example = createExample();
        setFile(example);
        setIsExample(true);
        runAnalysis(example);
    }

    return (
        <div className={`workspace theme-${kind}`}>
            <Link to="/" className="back-link"><Icon name="back" size={16} /> Overview</Link>
            <header className="workspace-heading">
                <span className="tool-icon"><Icon name={icon} size={26} /></span>
                <h1>{title}</h1>
                <p>{description}</p>
                {isBrowserDemo && <p>Live ONNX inference runs on this device. The first run downloads the model.</p>}
            </header>

            <div className="workspace-grid">
                <section className="workspace-panel input-panel" aria-labelledby="input-title">
                    <h2 id="input-title">Signal input</h2>
                    <div className="example-option">
                        <div>
                            <h3>Synthetic example</h3>
                            <p>{isWalkthrough ? "View saved model output for the built-in sample." : "Run the model on a built-in sample."}</p>
                        </div>
                        <button className="button button-accent" type="button" onClick={runExample} disabled={loading}>
                            <Icon name="play" size={16} /> {isWalkthrough ? "View example result" : "Run example"}
                        </button>
                    </div>
                    {!isWalkthrough && (
                        <>
                            <div className="upload-divider"><span>or use your own file</span></div>
                            <label className={`upload-zone${loading ? " upload-disabled" : ""}`}>
                                <span className="upload-icon"><Icon name="upload" size={22} /></span>
                                <span>Choose a file</span>
                                <small>{format}</small>
                                <input type="file" accept={accept} onChange={changeFile} disabled={loading} />
                            </label>
                        </>
                    )}
                    {file && (
                        <p className="file-selection">
                            <Icon name="check" size={16} />
                            <span>{file.name}</span>
                            {isExample && <small>Example</small>}
                        </p>
                    )}
                    {kind === "pcg" && file && <AudioPreview file={file} />}
                    {file && !isExample && (
                        <button className="button button-accent upload-submit" type="button" onClick={() => runAnalysis(file)} disabled={loading}>
                            <Icon name={icon} size={18} /> {action}
                        </button>
                    )}
                </section>

                <section className="workspace-panel output-panel" aria-labelledby="result-title" aria-busy={loading}>
                    <div className="output-heading">
                        <h2 id="result-title">Analysis result</h2>
                        {result && <span className="result-status"><Icon name="check" size={16} /> {isWalkthrough ? "Precomputed result" : "Complete"}</span>}
                    </div>
                    {loading && (
                        <div className="result-placeholder" role="status">
                            <span className="loader-spinner" aria-hidden="true" />
                            <p>{isWalkthrough ? "Loading example result…" : "Running model inference…"}</p>
                        </div>
                    )}
                    {error && <p className="feedback-error" role="alert">{error}</p>}
                    {!result && !loading && !error && (
                        <div className="result-placeholder">
                            <div className="placeholder-trace"><SignalPreview kind={kind} /></div>
                            <p>{isWalkthrough ? "Open the example to explore the precomputed model output." : "Run the example or analyze a file to see the model output."}</p>
                        </div>
                    )}
                    {result && children(result)}
                </section>
            </div>
        </div>
    );
}

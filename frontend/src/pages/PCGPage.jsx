import AnalysisWorkspace from "../components/AnalysisWorkspace";
import { predictPCG } from "../api/medicalApi";
import { createPCGExample } from "../demo/signals";
import { isBrowserDemo } from "../demo/mode";

const analyze = import.meta.env.MODE === "browser-demo"
    ? async (file) => (await import("../demo/browserInference")).classifyInBrowser(file)
    : predictPCG;

function PCGResult({ result }) {
    const confidence = Number.isFinite(result.confidence) ? (result.confidence * 100).toFixed(1) + "%" : "Unavailable";

    return (
        <>
            <div className="prediction-summary">
                <div>
                    <span>Predicted class</span>
                    <strong>{result.prediction || "Unknown"}</strong>
                </div>
                <div>
                    <span>Model confidence</span>
                    <strong>{confidence}</strong>
                </div>
            </div>
            {result.probabilities && (
                <div className="confidence-list">
                    {Object.entries(result.probabilities).map(([label, probability]) => {
                        const percent = (probability * 100).toFixed(1);
                        return (
                            <div className="confidence-item" key={label}>
                                <label><span>{label}</span><strong>{percent}%</strong>
                                    <meter min={0} max={100} value={percent}>{percent}%</meter>
                                </label>
                            </div>
                        );
                    })}
                </div>
            )}
        </>
    );
}

export default function PCGPage() {
    return (
        <AnalysisWorkspace kind="pcg" title="Heart-sound classification"
            description="Listen to a phonocardiogram recording and see the model’s normal and abnormal class scores."
            format={isBrowserDemo ? "WAV recording · up to 60 seconds" : "WAV heart-sound recording"}
            accept=".wav" action="Classify heart sound"
            createExample={createPCGExample} analyze={analyze}>
            {(result) => <PCGResult result={result} />}
        </AnalysisWorkspace>
    );
}

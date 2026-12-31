import AnalysisWorkspace from "../components/AnalysisWorkspace";
import ECGPlot from "../components/ECGPlot";
import { segmentECG } from "../api/medicalApi";
import { createECGExample } from "../demo/signals";
import { isBrowserDemo } from "../demo/mode";

const analyze = import.meta.env.MODE === "browser-demo"
    ? async (file) => (await import("../demo/browserInference")).segmentInBrowser(file)
    : segmentECG;

const waveClasses = [
    { value: "P-wave", label: "P wave", color: "p-wave" },
    { value: "QRS", label: "QRS complex", color: "qrs" },
    { value: "T-wave", label: "T wave", color: "t-wave" },
];

function ECGResult({ result }) {
    if (!result.plot_json) return <p className="feedback-error" role="status">The model returned no plot data.</p>;

    return (
        <>
            <ul className="wave-legend" aria-label="Predicted regions by class">
                {waveClasses.map(({ value, label, color }) => {
                    const count = result.regions?.filter((region) => region.class === value).length ?? 0;
                    return <li key={value}><span className={color} /> {label} <strong>{count}</strong></li>;
                })}
            </ul>
            <ECGPlot plotJson={result.plot_json} regions={result.regions} />
        </>
    );
}

export default function ECGPage() {
    return (
        <AnalysisWorkspace kind="ecg" title="ECG wave segmentation"
            description="Label the P wave, QRS complex, and T wave in a single-lead ECG."
            format={isBrowserDemo ? "NPY waveform · up to 50,000 samples" : "NPY waveform or WebDataset TAR"}
            accept={isBrowserDemo ? ".npy" : ".npy,.tar"} action="Segment ECG"
            createExample={createECGExample} analyze={analyze}>
            {(result) => <ECGResult result={result} />}
        </AnalysisWorkspace>
    );
}

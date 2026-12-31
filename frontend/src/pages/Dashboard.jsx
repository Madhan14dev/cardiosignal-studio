import { Link } from "react-router-dom";
import Icon from "../components/Icon";
import SignalPreview from "../components/SignalPreview";
import { isBrowserDemo, isWalkthrough } from "../demo/mode";

const demos = [
    {
        kind: "ecg",
        icon: "pulse",
        title: "ECG wave segmentation",
        description: "See where the P wave, QRS complex, and T wave begin and end on an ECG trace.",
        format: "NPY or TAR",
        action: "Open ECG Studio",
    },
    {
        kind: "pcg",
        icon: "audio",
        title: "Heart-sound classification",
        description: "Listen to a recording and see how the model scores it as normal or abnormal.",
        format: "WAV audio",
        action: "Open PCG Studio",
    },
];

export default function Dashboard() {
    return (
        <div className="overview">
            <section className="hero" aria-labelledby="hero-title">
                <div className="hero-art" aria-hidden="true" />
                <div className="hero-copy">
                    <p className="eyebrow"><span className="status-dot" /> {isWalkthrough ? "Project walkthrough" : isBrowserDemo ? "Browser inference trial" : "Applied machine learning"}</p>
                    <h1 id="hero-title">Explore ECG and <span>heart sounds.</span></h1>
                    <p className="hero-description">{isWalkthrough
                        ? "Explore precomputed ECG segmentation and heart-sound classification on two synthetic signals."
                        : "Segment ECG waves and classify heart sounds in an interactive research demo. Use a built-in example or bring your own signal."}</p>
                    <div className="hero-actions">
                        <Link className="button button-mint" to="/ecg"><Icon name="pulse" size={18} /> Try ECG demo <Icon name="arrow" size={17} /></Link>
                        <Link className="button button-ghost-light" to="/pcg"><Icon name="audio" size={18} /> Try heart sounds</Link>
                    </div>
                </div>
                <figure className="hero-trace">
                    <figcaption><span><span className="status-dot" /> ECG preview</span><span>Synthetic signal</span></figcaption>
                    <SignalPreview dark />
                </figure>
            </section>

            <section className="overview-section" aria-labelledby="demos-title">
                <div className="section-heading">
                    <div>
                        <h2 id="demos-title">Interactive demos</h2>
                        <p>{isWalkthrough ? "Listen to a sample and inspect the saved model results." : "Both studios include a sample you can run right away."}</p>
                        {isWalkthrough && (
                            <a className="demo-link" href={import.meta.env.BASE_URL + "onnx/"}>Try live browser inference <Icon name="external" size={15} /></a>
                        )}
                    </div>
                </div>
                <div className="demo-grid">
                    {demos.map(({ kind, icon, title, description, format, action }) => (
                        <Link key={kind} to={`/${kind}`} className={`demo-card theme-${kind}`}>
                            <div className="demo-card-header">
                                <span className="tool-icon"><Icon name={icon} size={24} /></span>
                                <span className="format-label">{isWalkthrough ? "Synthetic example" : isBrowserDemo && kind === "ecg" ? "NPY" : format}</span>
                            </div>
                            <h3>{title}</h3>
                            <p>{description}</p>
                            <div className="demo-trace"><SignalPreview kind={kind} /></div>
                            <span className="demo-link">{action} <Icon name="arrow" size={17} /></span>
                        </Link>
                    ))}
                </div>
            </section>

            <section className="overview-section project-section" aria-labelledby="project-title">
                <div className="section-heading">
                    <div>
                        <h2 id="project-title">Under the hood</h2>
                        <p>Two PyTorch models served through FastAPI and explored in React.</p>
                    </div>
                </div>
                <div className="project-grid">
                    <article className="project-card">
                        <Icon name="layers" size={23} />
                        <h3>Model pipeline</h3>
                        <p>The ECG model labels each sample in a waveform. The heart-sound model classifies a log-Mel spectrogram with CNN v2.</p>
                        <ul className="stack-list" aria-label="Technology stack">
                            <li>PyTorch</li><li>FastAPI</li><li>React</li><li>Docker</li>
                        </ul>
                    </article>
                    <article className="project-card">
                        <Icon name="check" size={23} />
                        <h3>Held-out evaluation</h3>
                        <dl className="evaluation">
                            <div><dt>ECG mean IoU</dt><dd>81.06%</dd><small>1,792 padded test windows</small></div>
                            <div><dt>PCG AUROC</dt><dd>97.84%</dd><small>655 test recordings</small></div>
                        </dl>
                    </article>
                </div>
            </section>
        </div>
    );
}

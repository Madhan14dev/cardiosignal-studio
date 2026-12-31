import { Link } from "react-router-dom";

export default function Dashboard() {
    const pcgStats = [
        { label: "AUROC", value: "97.84%", trend: "SOTA Class", glowClass: "blue" },
        { label: "F1-Score", value: "90.52%", trend: "High Harmony", glowClass: "emerald" },
        { label: "Sensitivity", value: "90.70%", trend: "Murmur Recall", glowClass: "emerald" },
        { label: "Specificity", value: "93.70%", trend: "Normal Recall", glowClass: "blue" },
        { label: "Precision", value: "90.35%", trend: "Reliable Positive", glowClass: "emerald" },
        { label: "Balanced Accuracy", value: "92.20%", trend: "Robust", glowClass: "blue" },
    ];

    const ecgStats = [
        { label: "Mean IoU", value: "81.06%", trend: "Optimal Overlay", glowClass: "blue" },
        { label: "Mean Precision", value: "87.81%", trend: "Isolate Waves", glowClass: "emerald" },
        { label: "Mean Recall", value: "91.09%", trend: "Catch Waves", glowClass: "emerald" },
        { label: "Mean F1-Score", value: "89.36%", trend: "Clinical Grade", glowClass: "emerald" },
        { label: "Boundary Error", value: "2.39%", trend: "Ultra Precise", glowClass: "rose" },
    ];

    return (
        <>
            <header className="page-header">
                <h1 className="page-title">
                    CardioSignal Studio <span className="page-title-accent">Dashboard</span>
                </h1>
                <p className="page-subtitle">Clinical model evaluation Overview</p>
            </header>

            {/* PCG Model Performance Section */}
            <h2 className="section-label" style={{ marginTop: 0 }}>PCG Model Performance (Murmur Classification)</h2>
            <div className="stats-grid" style={{ marginBottom: 32 }}>
                {pcgStats.map((stat, i) => (
                    <div key={i} className="stat-card">
                        <div className={`stat-card-glow ${stat.glowClass}`} />
                        <p className="stat-label">{stat.label}</p>
                        <p className="stat-value">{stat.value}</p>
                        <span className="stat-trend">
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                                <polyline points="23 6 13.5 15.5 8.5 10.5 1 18" />
                                <polyline points="17 6 23 6 23 12" />
                            </svg>
                            {stat.trend}
                        </span>
                    </div>
                ))}
            </div>

            {/* ECG Model Performance Section */}
            <h2 className="section-label">ECG Model Performance (Wave Segmentation)</h2>
            <div className="stats-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", marginBottom: 32 }}>
                {ecgStats.map((stat, i) => (
                    <div key={i} className="stat-card">
                        <div className={`stat-card-glow ${stat.glowClass}`} />
                        <p className="stat-label">{stat.label}</p>
                        <p className="stat-value">{stat.value}</p>
                        <span className="stat-trend">
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                                <polyline points="23 6 13.5 15.5 8.5 10.5 1 18" />
                                <polyline points="17 6 23 6 23 12" />
                            </svg>
                            {stat.trend}
                        </span>
                    </div>
                ))}
            </div>

            {/* Quick Analysis */}
            <h2 className="section-label">Quick Analysis Tools</h2>
            <div className="actions-grid">
                <Link to="/pcg" className="action-card">
                    <div className="action-card-icon pcg">
                        <svg viewBox="0 0 24 24">
                            <path d="M19.5 13.572 12 21l-7.5-7.428A5 5 0 1 1 12 6.006a5 5 0 1 1 7.5 7.566Z" />
                            <path d="M4.5 12h2l2-4 3 8 2-4h2" />
                        </svg>
                    </div>
                    <div className="action-card-content">
                        <h3 className="action-card-title">PCG Classification</h3>
                        <p className="action-card-desc">
                            Analyze Phonocardiogram signals to detect heart murmurs and abnormal valve sounds.
                        </p>
                    </div>
                    <span className="action-card-arrow">→</span>
                </Link>

                <Link to="/ecg" className="action-card">
                    <div className="action-card-icon ecg">
                        <svg viewBox="0 0 24 24">
                            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                        </svg>
                    </div>
                    <div className="action-card-content">
                        <h3 className="action-card-title">ECG Segmentation</h3>
                        <p className="action-card-desc">
                            Advanced electrocardiogram segmentation isolating P, QRS, and T waves with precision.
                        </p>
                    </div>
                    <span className="action-card-arrow">→</span>
                </Link>
            </div>
        </>
    );
}

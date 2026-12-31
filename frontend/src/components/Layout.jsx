import { Link, useLocation } from "react-router-dom";

/* Inline SVG Icons — production-grade Lucide-style */
const icons = {
    dashboard: (
        <svg viewBox="0 0 24 24">
            <rect x="3" y="3" width="7" height="7" rx="1.5" />
            <rect x="14" y="3" width="7" height="4" rx="1.5" />
            <rect x="14" y="11" width="7" height="10" rx="1.5" />
            <rect x="3" y="14" width="7" height="7" rx="1.5" />
        </svg>
    ),
    heartPulse: (
        <svg viewBox="0 0 24 24">
            <path d="M19.5 13.572 12 21l-7.5-7.428A5 5 0 1 1 12 6.006a5 5 0 1 1 7.5 7.566Z" />
            <path d="M4.5 12h2l2-4 3 8 2-4h2" />
        </svg>
    ),
    activity: (
        <svg viewBox="0 0 24 24">
            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
        </svg>
    ),
};

export default function Layout({ children }) {
    const location = useLocation();

    const navItems = [
        { path: "/", label: "Dashboard", icon: "dashboard" },
        { path: "/pcg", label: "PCG Classification", icon: "heartPulse" },
        { path: "/ecg", label: "ECG Segmentation", icon: "activity" },
    ];

    return (
        <div className="app-shell">
            {/* Sidebar */}
            <aside className="sidebar">
                <div className="sidebar-brand">
                    <div className="sidebar-brand-icon">
                        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#fff" strokeWidth="2">
                            <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
                        </svg>
                    </div>
                    <div className="sidebar-brand-text">
                        CardioSignal <span>Studio</span>
                    </div>
                </div>

                <nav className="sidebar-nav">
                    <div className="sidebar-nav-label">Navigation</div>
                    {navItems.map((item) => {
                        const isActive = location.pathname === item.path;
                        return (
                            <Link
                                key={item.path}
                                to={item.path}
                                className={`sidebar-link ${isActive ? "active" : ""}`}
                            >
                                <span className="sidebar-link-icon">{icons[item.icon]}</span>
                                {item.label}
                            </Link>
                        );
                    })}
                </nav>

                <div className="sidebar-footer">
                    <p className="sidebar-footer-text">
                        Version 1.0
                    </p>
                </div>
            </aside>

            {/* Main Content */}
            <main className="main-content">
                <div className="page-container">
                    {children}
                </div>
            </main>
        </div>
    );
}

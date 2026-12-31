import { useEffect } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import Icon from "./Icon";
import { isBrowserDemo, isWalkthrough } from "../demo/mode";

const repositoryUrl = "https://github.com/Madhan14dev/cardiosignal-studio";
const pages = [
    { to: "/", label: "Overview", end: true },
    { to: "/ecg", label: "ECG Studio" },
    { to: "/pcg", label: "PCG Studio" },
];

export default function Layout({ children }) {
    const { pathname } = useLocation();

    useEffect(() => {
        window.scrollTo(0, 0);
    }, [pathname]);

    return (
        <>
            <a className="skip-link" href="#main-content" onClick={(event) => {
                if (!isWalkthrough && !isBrowserDemo) return;
                event.preventDefault();
                document.getElementById("main-content").focus();
            }}>Skip to content</a>
            <header className="site-header">
                <div className="shell header-inner">
                    <Link to="/" className="wordmark" aria-label="CardioSignal Studio home">
                        <span className="brand-mark"><Icon name="pulse" size={23} /></span>
                        <span>CardioSignal<span className="wordmark-studio"> Studio</span></span>
                    </Link>
                    <nav className="site-nav" aria-label="Main navigation">
                        {pages.map(({ to, label, end }) => (
                            <NavLink key={to} to={to} end={end}>{label}</NavLink>
                        ))}
                    </nav>
                    <a className="source-link" href={repositoryUrl} target="_blank" rel="noreferrer" aria-label="GitHub repository (opens in a new tab)">
                        <Icon name="github" size={17} />
                        <span>GitHub</span>
                        <Icon name="external" size={14} />
                    </a>
                </div>
            </header>
            <main className="shell main-content" id="main-content" tabIndex={-1}>{children}</main>
            <footer className="site-footer">
                <div className="shell footer-inner">
                    <span><Icon name="pulse" size={17} /> CardioSignal Studio</span>
                    <span>Research prototype</span>
                </div>
            </footer>
        </>
    );
}

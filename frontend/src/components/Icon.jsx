const symbols = {
    pulse: <path d="M2 12h5l3-7 4 14 3-7h5" />,
    audio: <path d="M3 10v4m4-7v10m5-14v18m5-14v10m4-7v4" />,
    arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
    back: <path d="M20 12H5m6 6-6-6 6-6" />,
    external: <path d="M7 17 17 7M7 7h10v10" />,
    upload: <path d="M12 16V4m-5 5 5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />,
    play: <path d="m8 5 12 7-12 7z" />,
    layers: <path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5" />,
    terminal: <path d="m5 7 5 5-5 5m7 0h7" />,
    check: <path d="m5 12 4 4L19 6" />,
    github: <path d="M9 19c-4 1.5-4-2-6-2.5m12 5v-3.9a3.4 3.4 0 0 0-.9-2.7c3-.3 6.1-1.4 6.1-6.7A5.2 5.2 0 0 0 18.8 5a4.9 4.9 0 0 0-.1-3.3s-1.1-.4-3.6 1.3a12.8 12.8 0 0 0-6.5 0C6.1 1.3 5 1.7 5 1.7A4.9 4.9 0 0 0 4.9 5a5.2 5.2 0 0 0-1.4 3.3c0 5.2 3.1 6.3 6.1 6.7a3.4 3.4 0 0 0-.9 2.6v3.9" />,
};

export default function Icon({ name, size = 20 }) {
    return (
        <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24"
            fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
            {symbols[name]}
        </svg>
    );
}

import { useEffect, useMemo, useRef, useState } from "react";

const waveStyles = {
    "P-wave": { fill: "rgba(124, 88, 189, .18)", marker: "#7655a8" },
    QRS: { fill: "rgba(5, 129, 91, .19)", marker: "#07835d" },
    "T-wave": { fill: "rgba(181, 106, 49, .21)", marker: "#a95d29" },
};

function parsePlot(plotJson) {
    try {
        const plot = JSON.parse(plotJson);
        if (Array.isArray(plot?.data)) return { plot };
    } catch {
        return { error: "The waveform data could not be read." };
    }
    return { error: "The response did not contain a waveform." };
}

export default function ECGPlot({ plotJson, regions }) {
    const plotRef = useRef(null);
    const [renderError, setRenderError] = useState(null);
    const { plot, error: parseError } = useMemo(() => parsePlot(plotJson), [plotJson]);

    useEffect(() => {
        if (!plot || !plotRef.current) return;
        const target = plotRef.current;
        let cancelled = false;
        let renderer;

        async function draw() {
            renderer = (await import("plotly.js/dist/plotly-basic.min.js")).default;
            if (cancelled) return;

            const traces = plot.data.map((trace) => {
                const wave = waveStyles[trace.name];
                return trace.mode?.includes("markers")
                    ? { ...trace, marker: { ...trace.marker, color: wave?.marker ?? "#48746a" } }
                    : { ...trace, line: { ...trace.line, color: "#164437", width: 1.5 } };
            });
            const shapes = (regions || []).map(({ class: wave, start, end }) => ({
                type: "rect", xref: "x", yref: "paper", x0: start - 0.5, x1: end + 0.5,
                y0: 0, y1: 1, fillcolor: waveStyles[wave]?.fill ?? "transparent",
                line: { width: 0 }, layer: "below",
            }));
            const axis = { gridcolor: "#e6eee9", zerolinecolor: "#c9d9d1", fixedrange: false };

            await renderer.newPlot(target, traces, {
                ...plot.layout,
                autosize: true,
                width: undefined,
                height: undefined,
                title: undefined,
                template: undefined,
                font: { family: "DM Sans, system-ui, sans-serif", size: 11, color: "#4d6660" },
                paper_bgcolor: "transparent",
                plot_bgcolor: "#ffffff",
                showlegend: false,
                xaxis: { ...plot.layout?.xaxis, ...axis, title: { text: "Sample" } },
                yaxis: { ...plot.layout?.yaxis, ...axis, title: { text: "" } },
                shapes: [...(plot.layout?.shapes || []), ...shapes],
                margin: { t: 16, r: 16, b: 45, l: 42 },
            }, { responsive: true, displayModeBar: false, displaylogo: false });
        }

        draw().catch(() => {
            if (!cancelled) setRenderError("The waveform plot could not be rendered.");
        });
        return () => {
            cancelled = true;
            renderer?.purge(target);
        };
    }, [plot, regions]);

    const error = parseError || renderError;
    if (error) return <p className="feedback-error" role="alert">{error}</p>;

    return <div className="ecg-plot" ref={plotRef} role="img" aria-label="ECG waveform with predicted wave regions" />;
}

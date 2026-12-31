import { useEffect, useRef, useState } from "react";

export default function ECGPlot({ plotJson, regions }) {
    const plotRef = useRef(null);
    const [renderError, setRenderError] = useState(null);

    useEffect(() => {
        if (!plotJson || !plotRef.current) return;

        let parsed;
        try {
            parsed = JSON.parse(plotJson);
        } catch (err) {
            console.error("Plot parse error:", err);
            setRenderError("Failed to parse plot data: " + err.message);
            return;
        }

        if (!parsed.data || !Array.isArray(parsed.data)) {
            setRenderError("Invalid plot structure: data is not an array");
            return;
        }

        // Style traces for dark theme
        const styledData = parsed.data.map((trace, idx) => {
            if (trace.type === "scatter" || !trace.type) {
                return {
                    ...trace,
                    line: {
                        ...trace.line,
                        color: "#2647efe5",
                        width: 1.8,
                    },
                };
            }
            return trace;
        });

        // Build region shapes for segmentation coloring
        const regionShapes = [];
        const regionAnnotations = [];
        const classStyles = {
            P:   { fill: "rgba(238, 241, 60, 0.88)", border: "rgba(232, 216, 47, 0.92)" },
            QRS: { fill: "rgba(5, 150, 105, 0.28)",  border: "rgba(5, 150, 105, 0.55)" },
            T:   { fill: "rgba(233, 134, 20, 0.28)",  border: "rgba(217, 119, 6, 0.55)" },
        };

        if (regions && Array.isArray(regions)) {
            regions.forEach((region) => {
                const style = classStyles[region.class] || { fill: "rgba(148,163,184,0.08)", border: "rgba(148,163,184,0.2)" };
                regionShapes.push({
                    type: "rect",
                    xref: "x",
                    yref: "paper",
                    x0: region.start,
                    x1: region.end,
                    y0: 0,
                    y1: 1,
                    fillcolor: style.fill,
                    line: { color: style.border, width: 0.5 },
                    layer: "below",
                });
            });
        }

        const layout = {
            ...parsed.layout,
            responsive: true,
            paper_bgcolor: "transparent",
            plot_bgcolor: "transparent",
            font: {
                family: "Inter, system-ui, sans-serif",
                size: 12,
                color: "#475569",
            },
            xaxis: {
                ...parsed.layout?.xaxis,
                gridcolor: "rgba(226, 232, 240, 0.8)",
                zerolinecolor: "rgba(203, 213, 225, 0.8)",
                linecolor: "rgba(226, 232, 240, 0.8)",
                tickfont: { color: "#64748b", size: 11 },
            },
            yaxis: {
                ...parsed.layout?.yaxis,
                gridcolor: "rgba(226, 232, 240, 0.8)",
                zerolinecolor: "rgba(203, 213, 225, 0.8)",
                linecolor: "rgba(226, 232, 240, 0.8)",
                tickfont: { color: "#64748b", size: 11 },
            },
            shapes: [...(parsed.layout?.shapes || []), ...regionShapes],
            margin: { t: 28, r: 16, b: 40, l: 48 },
        };

        if (window.Plotly) {
            window.Plotly.newPlot(plotRef.current, styledData, layout, {
                displayModeBar: false,
                responsive: true,
            }).catch((err) => {
                console.error("Plot rendering error:", err);
                setRenderError(err?.message || "Unknown error");
            });
        } else {
            setRenderError("Plotly library not loaded.");
        }

        return () => {
            if (window.Plotly && plotRef.current) {
                window.Plotly.purge(plotRef.current);
            }
        };
    }, [plotJson, regions]);

    if (renderError) {
        return (
            <div className="alert alert-error">
                <span className="alert-icon">✕</span>
                Plot rendering failed: {renderError}
            </div>
        );
    }

    if (!plotJson) {
        return (
            <div className="empty-state" style={{ minHeight: 160 }}>
                <p className="empty-state-text">No plot data provided</p>
            </div>
        );
    }

    return (
        <div style={{ width: "100%", height: "480px" }}>
            <div ref={plotRef} style={{ width: "100%", height: "100%" }} />
        </div>
    );
}
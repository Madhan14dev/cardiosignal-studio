import { useEffect, useRef } from "react";
import { ecgSignal, pcgSignal } from "../demo/signals";

export default function SignalPreview({ kind = "ecg", dark = false }) {
    const ref = useRef(null);

    useEffect(() => {
        const canvas = ref.current;
        const context = canvas.getContext("2d");
        const { width, height } = canvas;
        const isAudio = kind === "pcg";
        const signal = isAudio ? pcgSignal : ecgSignal;
        const center = height * (isAudio ? 0.5 : 0.68);
        const amplitude = height * (isAudio ? 0.43 : 0.62);

        context.clearRect(0, 0, width, height);
        context.beginPath();
        for (let x = 0; x <= width; x++) {
            const y = center - signal((x / width) * 2.55) * amplitude;
            if (x === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
        }
        context.strokeStyle = dark ? "#83f7bc" : isAudio ? "#7754b6" : "#07835d";
        context.lineWidth = isAudio ? 1.6 : 2.5;
        context.lineJoin = "round";
        context.stroke();
    }, [kind, dark]);

    return <canvas className="signal-canvas" ref={ref} width="640" height="112" aria-hidden="true" />;
}

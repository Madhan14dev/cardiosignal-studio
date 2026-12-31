const ECG_SAMPLE_RATE = 250;
// Use a browser-friendly WAV rate. The model resamples the input to 2 kHz.
const PCG_SAMPLE_RATE = 16000;

function peak(time, center, width) {
    return Math.exp(-(((time - center) / width) ** 2));
}

export function ecgSignal(time) {
    const phase = time % 0.84;
    return 0.1 * peak(phase, 0.18, 0.035)
        - 0.14 * peak(phase, 0.28, 0.01)
        + 0.95 * peak(phase, 0.30, 0.014)
        - 0.23 * peak(phase, 0.33, 0.012)
        + 0.23 * peak(phase, 0.51, 0.065);
}

export function pcgSignal(time) {
    const phase = time % 0.82;
    const first = peak(phase, 0.12, 0.025) * Math.sin(2 * Math.PI * 56 * phase);
    const second = 0.55 * peak(phase, 0.38, 0.018) * Math.sin(2 * Math.PI * 76 * phase);
    return first + second;
}

export function createECGExample() {
    const sampleCount = 15 * ECG_SAMPLE_RATE;
    const header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${sampleCount},), }`;
    // NumPy v1.0 stores a 10-byte prefix followed by a padded ASCII header.
    const padding = (16 - ((10 + header.length + 1) % 16)) % 16;
    const headerBytes = new TextEncoder().encode(header + " ".repeat(padding) + "\n");
    const buffer = new ArrayBuffer(10 + headerBytes.length + sampleCount * 4);
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    bytes.set([0x93, 78, 85, 77, 80, 89, 1, 0]);
    view.setUint16(8, headerBytes.length, true);
    bytes.set(headerBytes, 10);
    for (let sample = 0; sample < sampleCount; sample++) {
        view.setFloat32(10 + headerBytes.length + sample * 4, ecgSignal(sample / ECG_SAMPLE_RATE), true);
    }
    return new File([buffer], "synthetic-ecg.npy", { type: "application/octet-stream" });
}

export function createPCGExample() {
    const sampleCount = 15 * PCG_SAMPLE_RATE;
    const buffer = new ArrayBuffer(44 + sampleCount * 2);
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    const encoder = new TextEncoder();
    bytes.set(encoder.encode("RIFF"), 0);
    view.setUint32(4, buffer.byteLength - 8, true);
    bytes.set(encoder.encode("WAVEfmt "), 8);
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, PCG_SAMPLE_RATE, true);
    view.setUint32(28, PCG_SAMPLE_RATE * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    bytes.set(encoder.encode("data"), 36);
    view.setUint32(40, sampleCount * 2, true);
    for (let sample = 0; sample < sampleCount; sample++) {
        view.setInt16(44 + sample * 2, Math.round(9500 * pcgSignal(sample / PCG_SAMPLE_RATE)), true);
    }
    return new File([buffer], "synthetic-heart-sound.wav", { type: "audio/wav" });
}

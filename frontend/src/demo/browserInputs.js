export function normalize(samples, epsilon) {
    let sum = 0;
    for (const sample of samples) sum += sample;
    const mean = sum / samples.length;
    let squared = 0;
    for (const sample of samples) squared += (sample - mean) ** 2;
    const scale = Math.sqrt(squared / samples.length) + epsilon;
    return samples.map((sample) => (sample - mean) / scale);
}

export async function parseNpy(file) {
    const buffer = await file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];
    if (bytes.length < 10 || !magic.every((value, index) => bytes[index] === value)) {
        throw new Error("Choose a NumPy .npy file containing a single ECG waveform.");
    }

    const view = new DataView(buffer);
    const version = bytes[6];
    if (![1, 2, 3].includes(version)) throw new Error("This NumPy file version is unsupported.");
    const headerStart = version === 1 ? 10 : 12;
    if (bytes.length < headerStart) throw new Error("The NumPy header is incomplete.");
    const headerSize = version === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
    const start = headerStart + headerSize;
    if (start > bytes.length) throw new Error("The NumPy header is incomplete.");
    const header = new TextDecoder().decode(bytes.subarray(headerStart, start));
    const description = header.match(/["']descr["']\s*:\s*["']([<>=|])([fiub]\d)["']/);
    const shape = header.match(/["']shape["']\s*:\s*\(\s*(\d+)\s*,\s*\)/);
    const readers = {
        f4: "getFloat32", f8: "getFloat64",
        i1: "getInt8", i2: "getInt16", i4: "getInt32",
        u1: "getUint8", u2: "getUint16", u4: "getUint32",
    };
    const reader = readers[description?.[2]];
    if (!shape || !reader) throw new Error("Use a one-dimensional numeric NumPy waveform.");

    const length = Number(shape[1]);
    const stride = Number(description[2][1]);
    if (length < 2 || length > 50000 || start + length * stride !== bytes.length) {
        throw new Error("Use a complete waveform with 2 to 50,000 samples.");
    }

    const samples = new Float32Array(length);
    for (let index = 0; index < length; index++) {
        samples[index] = view[reader](start + index * stride, description[1] !== ">");
        if (!Number.isFinite(samples[index])) throw new Error("The waveform must contain only finite values.");
    }
    return samples;
}

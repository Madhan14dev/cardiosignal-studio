import { env, InferenceSession, Tensor } from "onnxruntime-web/wasm";
import wasmBinary from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import wasmModule from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import ecgModel from "./models/ecg.onnx?url";
import pcgModel from "./models/pcg.onnx?url";
import { normalize, parseNpy } from "./browserInputs";
import { pcgFeatures } from "./pcgFeatures";

// GitHub Pages can serve WASM directly and does not require cross-origin isolation.
env.wasm.numThreads = 1;
env.wasm.wasmPaths = { wasm: wasmBinary, mjs: wasmModule };

const sessions = new Map();
const waves = ["Background", "P-wave", "QRS", "T-wave"];

function getSession(model) {
    if (!sessions.has(model)) {
        const loading = InferenceSession.create(model, { executionProviders: ["wasm"] }).catch((error) => {
            sessions.delete(model);
            throw error;
        });
        sessions.set(model, loading);
    }
    return sessions.get(model);
}

export async function segmentInBrowser(file) {
    const original = await parseNpy(file);
    const input = new Tensor("float32", normalize(original, 1e-8), [1, 1, original.length]);
    const session = await getSession(ecgModel);
    const { logits } = await session.run({ signal: input });
    const stride = logits.dims[2];
    const regions = [];
    let previous = 0;
    let start = 0;

    for (let index = 0; index <= original.length; index++) {
        let wave = 0;
        if (index < original.length) {
            for (let channel = 1; channel < waves.length; channel++) {
                if (logits.data[channel * stride + index] > logits.data[wave * stride + index]) wave = channel;
            }
        }
        if (wave === previous) continue;
        if (previous !== 0) regions.push({ class: waves[previous], start, end: index - 1 });
        previous = wave;
        start = index;
    }

    return {
        regions,
        plot_json: JSON.stringify({ data: [{ y: Array.from(original), mode: "lines", name: "ECG waveform" }] }),
    };
}

export async function classifyInBrowser(file) {
    const input = new Tensor("float32", await pcgFeatures(file), [1, 1, 80, 120]);
    const session = await getSession(pcgModel);
    const { logits } = await session.run({ signal: input });
    const [normal, abnormal] = logits.data;
    const normalScore = 1 / (1 + Math.exp(abnormal - normal));
    return {
        prediction: normal >= abnormal ? "Normal" : "Abnormal",
        confidence: Math.max(normalScore, 1 - normalScore),
        probabilities: { Normal: normalScore, Abnormal: 1 - normalScore },
    };
}

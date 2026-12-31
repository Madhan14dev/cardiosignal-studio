import { normalize } from "./browserInputs";

const DECODE_RATE = 16000;
const MODEL_RATE = 2000;
const FFT_SIZE = 256;
const HOP = 96;
const BANDS = 80;
const FRAMES = 120;

async function decodeMono(file) {
    const context = new OfflineAudioContext(1, 1, DECODE_RATE);
    const audio = await context.decodeAudioData(await file.arrayBuffer()).catch(() => {
        throw new Error("The browser could not decode this WAV file.");
    });
    if (!audio.length || audio.duration > 60) throw new Error("Choose a recording of up to 60 seconds.");

    const mono = new Float32Array(audio.length);
    for (let channel = 0; channel < audio.numberOfChannels; channel++) {
        const source = audio.getChannelData(channel);
        for (let index = 0; index < mono.length; index++) {
            mono[index] += source[index] / audio.numberOfChannels;
        }
    }
    return mono;
}

function downsample(mono) {
    // Short low-pass FIR before decimating the decoded signal from 16 to 2 kHz.
    const ratio = DECODE_RATE / MODEL_RATE;
    const radius = 64;
    const cutoff = 0.93 / ratio;
    const kernel = Float64Array.from({ length: 2 * radius + 1 }, (_, index) => {
        const offset = index - radius;
        const sinc = offset ? Math.sin(Math.PI * cutoff * offset) / (Math.PI * offset) : cutoff;
        return sinc * (0.5 + 0.5 * Math.cos(Math.PI * offset / (radius + 1)));
    });
    const gain = kernel.reduce((sum, value) => sum + value, 0);
    return Float32Array.from({ length: Math.ceil(mono.length / ratio) }, (_, index) => {
        const center = index * ratio;
        const first = Math.max(-radius, -center);
        const last = Math.min(radius, mono.length - 1 - center);
        let sample = 0;
        for (let offset = first; offset <= last; offset++) {
            sample += mono[center + offset] * kernel[offset + radius];
        }
        return sample / gain;
    });
}

function reflectPad(samples) {
    const minimum = 15 * MODEL_RATE;
    if (samples.length >= minimum) return samples;
    if (samples.length === 1) return new Float32Array(minimum).fill(samples[0]);
    const period = 2 * (samples.length - 1);
    return Float32Array.from({ length: minimum }, (_, index) => {
        const offset = index % period;
        return samples[Math.min(offset, period - offset)];
    });
}

const hann = Float64Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE));

function fft(real, imaginary) {
    for (let i = 1, reversed = 0; i < FFT_SIZE; i++) {
        let bit = FFT_SIZE >> 1;
        while (reversed & bit) {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if (i < reversed) [real[i], real[reversed]] = [real[reversed], real[i]];
    }

    for (let width = 2; width <= FFT_SIZE; width *= 2) {
        const half = width / 2;
        for (let column = 0; column < half; column++) {
            const angle = -2 * Math.PI * column / width;
            const cosine = Math.cos(angle);
            const sine = Math.sin(angle);
            for (let i = column; i < FFT_SIZE; i += width) {
                const j = i + half;
                const re = real[j] * cosine - imaginary[j] * sine;
                const im = real[j] * sine + imaginary[j] * cosine;
                real[j] = real[i] - re;
                imaginary[j] = imaginary[i] - im;
                real[i] += re;
                imaginary[i] += im;
            }
        }
    }
}

// Slaney's Mel scale is linear up to 1 kHz, the Nyquist frequency of the model input.
const filters = Array.from({ length: BANDS }, (_, band) => {
    const binWidth = MODEL_RATE / FFT_SIZE;
    const step = (MODEL_RATE / 2) / (BANDS + 1);
    const low = band * step;
    const high = (band + 2) * step;
    const start = Math.ceil(low / binWidth);
    const count = Math.floor(high / binWidth) - start + 1;
    return {
        start,
        weights: Float64Array.from({ length: count }, (_, index) => {
            const frequency = (start + index) * binWidth;
            return Math.min(frequency - low, high - frequency) / (step * step);
        }),
    };
});

export async function pcgFeatures(file) {
    const samples = reflectPad(normalize(downsample(await decodeMono(file)), 1e-6));
    const real = new Float64Array(FFT_SIZE);
    const imaginary = new Float64Array(FFT_SIZE);
    const power = new Float64Array(FFT_SIZE / 2 + 1);
    const features = new Float32Array(BANDS * FRAMES);
    let peak = -100;

    for (let frame = 0; frame <= Math.floor(samples.length / HOP); frame++) {
        imaginary.fill(0);
        for (let index = 0; index < FFT_SIZE; index++) {
            real[index] = (samples[frame * HOP + index - FFT_SIZE / 2] ?? 0) * hann[index];
        }
        fft(real, imaginary);
        for (let index = 0; index < power.length; index++) {
            power[index] = real[index] ** 2 + imaginary[index] ** 2;
        }
        filters.forEach(({ start, weights }, band) => {
            let energy = 0;
            weights.forEach((weight, offset) => { energy += weight * power[start + offset]; });
            const decibels = 10 * Math.log10(Math.max(energy, 1e-10));
            if (frame < FRAMES) features[band * FRAMES + frame] = decibels;
            peak = Math.max(peak, decibels);
        });
    }

    return features.map((value) => Math.max(value, peak - 80));
}

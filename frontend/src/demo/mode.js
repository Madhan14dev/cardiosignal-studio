export const isWalkthrough = import.meta.env.MODE === "walkthrough";
export const isBrowserDemo = import.meta.env.MODE === "browser-demo";

export async function loadSavedExample(kind) {
    const { default: example } = kind === "ecg"
        ? await import("./fixtures/ecg.json")
        : await import("./fixtures/pcg.json");
    return example;
}

import torch

from app.services.preprocessing import preprocess_pcg
from app.services.model_registry import ModelRegistry
from app.core.device import DEVICE
import time


CLASS_NAMES = {
    0: "Normal",
    1: "Abnormal"
}


class PCGService:

    def __init__(self):

        self.model = ModelRegistry.get_pcg_model()

    @torch.no_grad()
    def predict(self, audio_path):

        x = preprocess_pcg(audio_path)

        x = x.to(DEVICE)

        logits = self.model(x)

        probs = torch.softmax(
            logits,
            dim=1
        )[0]

        pred_idx = torch.argmax(probs).item()
        start = time.perf_counter()
        elapsed = time.perf_counter() - start

        return {
            "prediction": CLASS_NAMES[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": {
                CLASS_NAMES[i]: float(probs[i])
                for i in range(len(CLASS_NAMES))
            },
            "inference_time": elapsed * 1000
        }
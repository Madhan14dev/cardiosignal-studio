#!/usr/bin/env python3
"""
Inference script for the trained murmur classification model.

Usage:
    python inference.py <audio_file.wav>

Example:
    python inference.py /path/to/heart_sound.wav
"""

from pathlib import Path
import sys
import torch
import torchaudio
from models.murmur_model_small import MurmurModel
from config import SAMPLE_RATE, window_sec

def load_model(model_path, device):
    """Load the trained model from checkpoint."""
    model = MurmurModel().to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model

def preprocess_audio(audio_path, target_sr=SAMPLE_RATE, window_sec=window_sec, num_windows=2):
    """
    Load and preprocess audio file.

    Returns:
        torch.Tensor: shape (num_windows, window_samples)
    """
    wav, sr = torchaudio.load(audio_path)
    wav = wav.mean(0)  # Convert to mono

    # Resample if needed
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    # Normalize (RMS)
    rms = torch.sqrt(torch.mean(wav ** 2) + 1e-8)
    wav = wav / rms

    # Extract windows
    window_size = int(window_sec * target_sr)
    L = wav.shape[0]
    segments = []

    for _ in range(num_windows):
        if L < window_size:
            pad = window_size - L
            seg = torch.nn.functional.pad(wav, (0, pad))
        else:
            start = torch.randint(0, L - window_size + 1, (1,)).item()
            seg = wav[start:start + window_size]
        segments.append(seg)

    segments = torch.stack(segments)  # (W, T)
    return segments

def predict(model, segments, device, threshold=0.5):
    """
    Run inference on preprocessed segments.

    Args:
        model: trained MurmurModel
        segments: torch.Tensor of shape (num_windows, window_samples)
        device: torch.device
        threshold: classification threshold (default 0.5)

    Returns:
        dict with predictions and probabilities
    """
    with torch.no_grad():
        # Add batch dimension
        input_tensor = segments.unsqueeze(0).to(device)  # (1, W, T)
        B, W, T = input_tensor.shape
        input_flat = input_tensor.view(B * W, T)

        logits = model(input_flat)
        probs = torch.softmax(logits, dim=1)[:, 1]  # Probability of positive class

        # Average across windows
        prob_mean = probs.mean().item()
        pred = 1 if prob_mean > threshold else 0

    return {
        "prediction": pred,
        "probability": prob_mean,
        "window_probabilities": probs.cpu().numpy().tolist()
    }

def main():
    if len(sys.argv) < 2:
        print("Usage: python inference.py <audio_file.wav>")
        sys.exit(1)

    audio_path = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = str(Path(__file__).resolve().parents[2] / "supervised" / "hs_model/murmur_server_best_model_final.pt")

    print(f"Loading model from: {model_path}")
    model = load_model(model_path, device)
    print(f"Using device: {device}")

    print(f"Processing audio: {audio_path}")
    segments = preprocess_audio(audio_path)
    print(f"Segments shape: {segments.shape}")

    result = predict(model, segments, device)

    print("\n" + "="*40)
    print("PREDICTION RESULT")
    print("="*40)
    print(f"Predicted label: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Window probabilities: {[f'{p:.4f}' for p in result['window_probabilities']]}")
    print("="*40)

if __name__ == "__main__":
    main()

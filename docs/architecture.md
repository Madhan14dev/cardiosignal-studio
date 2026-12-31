# Architecture

The React frontend sends ECG and PCG files to the FastAPI backend. In Docker Compose, Nginx serves the frontend on port 5001 and proxies prediction, report, and health requests to the backend. The backend also exposes its OpenAPI documentation on port 8000.

| Workflow | Backend processing | Output |
| --- | --- | --- |
| PCG | Load the WAV recording, resample it, and extract a log-Mel spectrogram for the CNN v2 classifier | Normal or Abnormal prediction and class probabilities |
| ECG | Load one waveform from a NumPy file or WebDataset shard and normalize it for the ECG segmentation model | Sample labels, wave boundaries, and plot data for P waves, QRS complexes, and T waves |

The [model registry](../backend/app/services/model_registry.py) loads both [inference checkpoints](../backend/app/weights). The ECG checkpoint comes from [wave segmentation](../research/ecg/wave_segmentation), and the PCG checkpoint comes from [CNN v2 murmur classification](../research/pcg/murmur_classification/cnn_v2). Research training runs from the individual experiment directories.

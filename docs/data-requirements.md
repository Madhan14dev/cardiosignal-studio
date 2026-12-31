# Data requirements

## Application inputs

| Workflow | Input |
| --- | --- |
| PCG classification | One WAV heart-sound recording |
| ECG segmentation | One single-lead waveform as a one-dimensional NumPy `.npy` array, or a WebDataset `.tar` whose first sample contains `ecg.npy` |

The two checkpoints under [backend/app/weights](../backend/app/weights) are required for API startup.

## Research inputs

- [ECG wave segmentation](../research/ecg/wave_segmentation/DATA_REQUIREMENTS.md) documents WebDataset shards and the aligned waveform and mask arrays used for training.
- [ECG rhythm classification](../research/ecg/rhythm_classification/PHASE2_TRAINING_GUIDE.md) documents the rhythm-classification pipeline.
- [PCG murmur classification](../research/pcg/murmur_classification/cnn_v2/DATA_REQUIREMENTS.md) documents WAV recordings, labels, and dataset splits.
- [PCG multiphase experiments](../research/pcg/whisper_baselines/multiphase/HS_Model_Three_Phases_Knowledge.md) documents the Whisper and QuartzNet experiments.

Place separately obtained datasets in the `dataset/` or `datasets/` directory expected by the experiment. Some archived runs used external data or checkpoints. Set those paths in the relevant script or configuration before running the experiment. Git ignores dataset folders and generated research checkpoints.

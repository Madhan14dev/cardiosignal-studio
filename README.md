# CardioSignal Studio

A research web app that classifies heart sounds as normal or abnormal and highlights P waves, QRS complexes, and T waves in ECG recordings.

CardioSignal Studio grew out of the Chest Auscultation Solution (CAS) research project. React and Vite provide the interface, and FastAPI and PyTorch handle inference.

- [Live walkthrough](https://madhan14dev.github.io/cardiosignal-studio/) shows precomputed model results for the two synthetic examples.
- [Browser inference trial](https://madhan14dev.github.io/cardiosignal-studio/onnx/) runs both models locally in your browser using ONNX Runtime Web. See [browser demo notes](docs/browser-demo.md) for input formats and model export.

See the [live demo deployment guide](docs/deployment.md) to host the app and add the public URL to GitHub.

## Trained model performance

| Task | Model | Held-out results | Evaluation set |
| --- | --- | --- | --- |
| ECG wave segmentation | Temporal CNN, variant `2_2` | **81.06% mean IoU** across four classes. F1 was **85.67%** for P waves, **88.23%** for QRS complexes, and **86.92%** for T waves. | 1,792 padded windows scored out of 1,812 stored test windows |
| PCG murmur classification | CNN v2 with a temporal Transformer | **0.9784 AUROC**, **90.52% F1**, **90.70% sensitivity**, **93.70% specificity**, and **92.20% balanced accuracy**. | 655 recordings, including 258 murmur-positive and 397 murmur-negative recordings |

The archived ECG evaluator scored full batches and included padding as background. Scoring all 1,812 windows on their native 1,500-sample inputs yielded **75.96% mean IoU**. About 99% of the stored test windows came from QTDB. The PCG evaluator used a murmur probability threshold of 0.51. The demos choose the class with the higher score. [ECG evaluator](research/ecg/wave_segmentation/test_eva.py) · [PCG evaluator](research/pcg/murmur_classification/cnn_v2/test_evaluation.py)

### Evaluation figures

![ECG confusion matrix with percentages normalized by reference class. The largest off-diagonal error is T-wave samples predicted as background.](docs/assets/ecg-confusion-matrix.png)

*ECG segmentation on the 1,792 padded test windows. The matrix shows that 12.15% of reference T-wave samples were predicted as background.*

![ROC and precision–recall curves for PCG CNN v2, with dashed reference baselines.](docs/assets/pcg-roc-pr.png)

*PCG CNN v2 on 655 held-out recordings. The ROC and precision–recall curves show how performance changes across thresholds. The dashed line in the precision–recall panel marks the 39.4% murmur prevalence in this test set.*

## Datasets

| Task | Sources and labels | Training / validation / test |
| --- | --- | --- |
| ECG wave segmentation | QT Database (QTDB) and Lobachevsky University Database (LUDB). Recordings were split before windowing, then converted to 6-second single-lead windows at 250 Hz with masks for background, P waves, QRS complexes, and T waves. | 28,418 / 1,512 / 1,812 windows |
| PCG murmur classification | 6,548 labeled recordings from CirCor, CMDS, BMD, PASCAL, Yasean, and a PhysioNet collection. The split was stratified by source and murmur label at the recording level. | 5,238 / 655 / 655 recordings |

The repository contains the data preparation code and trained inference checkpoints. The training recordings and dataset manifests are kept separately, and the public demos use synthetic inputs. [Data requirements](docs/data-requirements.md) · [ECG data builder](research/ecg/wave_segmentation/data/final_seg_data.py) · [PCG manifest builder](research/pcg/murmur_classification/cnn_v2/data/data_pipeline.py)

## Approaches explored

### ECG wave segmentation

| Approach | What was explored |
| --- | --- |
| Frozen-encoder baseline | Train a segmentation head with cross-entropy while keeping the encoder frozen. [Baseline trainer](research/ecg/wave_segmentation/trainer_seg.py) |
| Loss and unfreezing variants | Compare weighted cross-entropy plus Dice with warm-up unfreezing against a progressive layer-unfreezing schedule. [Variant 2 trainer](research/ecg/wave_segmentation/train_seg_2.py) · [Variant 3 trainer](research/ecg/wave_segmentation/train_seg_3.py) |
| Separate ECG experiments | Explore temporal contrastive pretraining, binary QRS detection, and rhythm classification. [Pretraining](research/ecg/wave_segmentation/trainer_ssl_tcl.py) · [QRS detection](research/ecg/qrs_detection) · [Rhythm classification](research/ecg/rhythm_classification) |

**Deployed model.** Variant `2_2` uses a dilated 1D residual encoder and a segmentation head trained with weighted cross-entropy plus Dice.

### PCG murmur classification

| Approach | What was explored |
| --- | --- |
| Whisper baselines | Adapt Whisper models to classify heart-sound recordings. [Whisper experiments](research/pcg/whisper_baselines) |
| QuartzNet pretraining | Explore self-supervised learning for heart-sound representations. [QuartzNet experiments](research/pcg/quartznet_pretraining) |
| Residual CNNs | Train classifiers on log-Mel spectrograms, from residual baselines through CNN v1 and CNN v2. [CNN experiments](research/pcg/murmur_classification) |

**Deployed model.** CNN v2 combines 80-bin log-Mel features, a multiscale CNN, and a temporal Transformer. Barlow Twins pretraining was followed by two-stage fine-tuning with focal loss. The reported 655-record evaluations yielded **0.9784 AUROC** for CNN v2 and **0.9711 AUROC** for CNN v1. [Pretraining](research/pcg/murmur_classification/cnn_v2/ssl_train.py) · [Fine-tuning](research/pcg/murmur_classification/cnn_v2/finetune_train.py)

## Run with Docker Compose

Run this command from the repository root.

```sh
docker compose up --build
```

Open [CardioSignal Studio](http://localhost:5001) or the [FastAPI documentation](http://localhost:8000/docs). The first backend build installs PyTorch and the audio-processing dependencies. The two required inference checkpoints are in [the application weights directory](backend/app/weights).

## Run locally

Use Python 3.11 for the backend and Node.js 22.13+ on the Node 22 release line for the frontend.

Start the backend in one terminal from the repository root.

```powershell
cd backend
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r app/requirements.txt
.venv/Scripts/python.exe run.py
```

On macOS or Linux, use `python3.11` to create the environment and `.venv/bin/python` for the last two commands.

Start the frontend in a second terminal from the repository root.

```sh
cd frontend
npm ci
npm run dev
```

Open [the Vite development server](http://localhost:5173). To check the API, request [the health endpoint](http://localhost:8000/health/). The UI accepts a PCG `.wav` or a one-dimensional ECG `.npy` or WebDataset `.tar` with an `ecg.npy` entry.

## Repository layout

| Directory | Role |
| --- | --- |
| [frontend](frontend) | React interface for PCG classification and ECG visualization |
| [backend](backend) | FastAPI routes, PyTorch inference, checkpoints, and aggregate reports |
| [research/ecg](research/ecg) | Wave segmentation, rhythm classification, and QRS detection experiments |
| [research/pcg](research/pcg) | Whisper baselines, QuartzNet pretraining, and murmur classification experiments |
| [docs](docs) | [Architecture](docs/architecture.md) and [data requirements](docs/data-requirements.md) |

The application uses the ECG segmentation variant `2_2` and the PCG CNN v2. To run an experiment, start in its own directory so its local `data`, `models`, and `utils` modules resolve correctly. Research training requires separate datasets and, for some scripts, separate checkpoints.

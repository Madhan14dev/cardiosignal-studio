# CardioSignal Studio

A research web app that classifies heart sounds as normal or abnormal and highlights P waves, QRS complexes, and T waves in ECG recordings.

CardioSignal Studio grew out of the Chest Auscultation Solution (CAS) research project. React and Vite provide the interface, and FastAPI and PyTorch handle inference.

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

## Publish to GitHub

Create an empty GitHub repository named `cardiosignal-studio` and use the opening sentence of this README as its description. Replace `OWNER` with your GitHub user or organization. Review the staged files before committing.

```sh
git add .
git diff --cached --stat
git commit -m "Initial CardioSignal Studio publication"
git remote add origin https://github.com/OWNER/cardiosignal-studio.git
git push -u origin main
```

Before making the repository public, choose a project license and confirm the redistribution terms for the two bundled model checkpoints.

# GitHub Pages demos

The [walkthrough](https://madhan14dev.github.io/cardiosignal-studio/) displays saved predictions returned by the FastAPI backend for the built-in synthetic signals. Visitors can inspect the ECG trace and listen to the PCG example. Both examples are labeled as precomputed.

The [browser inference trial](https://madhan14dev.github.io/cardiosignal-studio/onnx/) uses ONNX Runtime Web with WebAssembly. It runs real inference on the built-in examples and on uploaded NPY or WAV files. Files are read in the browser and processed on the device.

| Input | Browser inference trial |
| --- | --- |
| ECG | One-dimensional numeric NumPy array with 2 to 50,000 finite samples |
| PCG | A browser-decodable WAV recording up to 60 seconds long |

The first inference downloads the runtime and the corresponding model. The PCG frontend uses the browser's audio decoder and a windowed-sinc downsampler, so its scores can differ from the Python backend's librosa resampling path. WebDataset TAR inputs remain available in the FastAPI app.

## Re-export the browser models

Use the backend's Python environment with its usual dependencies and the optional ONNX tools. The exporter checks the two graphs and compares representative inputs against the PyTorch models.

```sh
cd backend
python -m pip install onnx onnxruntime
python export_onnx.py
```

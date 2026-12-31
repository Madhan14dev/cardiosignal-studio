from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from app.services.model_registry import ModelRegistry

OUTPUT = Path(__file__).resolve().parents[1] / "frontend" / "src" / "demo" / "models"


def export(model, name, inputs, dynamic_axes=None):
    path = OUTPUT / f"{name}.onnx"
    model.cpu().eval()
    with torch.no_grad():
        torch.onnx.export(
            model, (inputs[0],), path, input_names=["signal"], output_names=["logits"],
            opset_version=18, dynamic_axes=dynamic_axes, dynamo=False, external_data=False,
        )
        onnx.checker.check_model(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        for sample in inputs:
            reference = model(sample).numpy()
            exported = session.run(["logits"], {"signal": sample.numpy()})[0]
            np.testing.assert_allclose(exported, reference, atol=2e-4, rtol=2e-4)
            print(f"{name} {tuple(sample.shape)} max logit error: {np.max(np.abs(exported - reference)):.3g}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    # Export the Transformer encoder using standard ONNX operators.
    torch.backends.mha.set_fastpath_enabled(False)
    generator = torch.Generator().manual_seed(101)
    ecg_inputs = [torch.randn(1, 1, n, generator=generator) for n in (3750, 1571)]
    export(
        ModelRegistry.get_ecg_model(), "ecg", ecg_inputs,
        dynamic_axes={"signal": {2: "samples"}, "logits": {2: "samples_out"}},
    )
    pcg_input = torch.randn(1, 1, 80, 120, generator=generator)
    export(ModelRegistry.get_pcg_model(), "pcg", [pcg_input])


if __name__ == "__main__":
    main()

# import torch
# import numpy as np

# from app.services.preprocessing import preprocess_ecg

# from app.services.model_registry import ModelRegistry

# from app.core.device import DEVICE


# CLASS_NAMES = {
#     0: "Background",
#     1: "P-wave",
#     2: "QRS",
#     3: "T-wave"
# }


# class ECGService:

#     def __init__(self):

#         self.model = (
#             ModelRegistry.get_ecg_model()
#         )

#     @torch.no_grad()
#     def segment(
#         self,
#         ecg_signal
#     ):

#         tensor = preprocess_ecg(
#             ecg_signal
#         )

#         tensor = tensor.to(DEVICE)

#         logits = self.model(tensor)

#         probs = torch.softmax(
#             logits,
#             dim=1
#         )

#         pred_mask = torch.argmax(
#             probs,
#             dim=1
#         )

#         pred_mask = (
#             pred_mask
#             .squeeze(0)
#             .cpu()
#             .numpy()
#         )

#         unique_classes = np.unique(
#             pred_mask
#         )

#         return {
#             "segmentation_mask":
#                 pred_mask.tolist(),

#             "detected_regions": [
#                 CLASS_NAMES[int(c)]
#                 for c in unique_classes
#             ]
#         }

import numpy as np
import torch

from app.services.preprocessing import (
    preprocess_ecg
)

from app.services.model_registry import (
    ModelRegistry
)

from app.services.ecg_loader import (
    load_single_sample
)

from app.services.visualization import (
    generate_ecg_plotly_json
)

from app.utils.segmentation import (
    mask_to_regions
)

from app.core.device import DEVICE


CLASS_NAMES = {
    0: "Background",
    1: "P-wave",
    2: "QRS",
    3: "T-wave"
}


class ECGService:

    def __init__(self):

        self.model = (
            ModelRegistry.get_ecg_model()
        )

    # ==========================================
    # RAW ECG SEGMENTATION
    # ==========================================

    @torch.no_grad()
    def segment(
        self,
        ecg_signal
    ):

        tensor = preprocess_ecg(
            ecg_signal
        )

        tensor = tensor.to(DEVICE)

        logits = self.model(
            tensor
        )

        probs = torch.softmax(
            logits,
            dim=1
        )

        pred_mask = torch.argmax(
            probs,
            dim=1
        )

        pred_mask = (
            pred_mask
            .squeeze(0)
            .cpu()
            .numpy()
        )

        unique_classes = np.unique(
            pred_mask
        )

        regions = mask_to_regions(
            pred_mask
        )

        return {

            "regions": regions,

            "detected_regions": [
                CLASS_NAMES[int(c)]
                for c in unique_classes
            ],

            "segmentation_mask":
                pred_mask.tolist()
        }

    # ==========================================
    # TAR DATASET SEGMENTATION
    # ==========================================

    @torch.no_grad()
    def segment_from_tar(
        self,
        tar_path,
        sample_index=0
    ):

        sample = load_single_sample(
            tar_path,
            sample_index
        )

        ecg = sample["ecg"]

        result = self.segment(
            ecg
        )

        plot_json = (
            generate_ecg_plotly_json(
                ecg,
                np.array(
                    result[
                        "segmentation_mask"
                    ]
                )
            )
        )

        result["plot_json"] = plot_json

        return result
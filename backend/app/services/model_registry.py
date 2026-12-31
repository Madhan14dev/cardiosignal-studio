import torch

from app.models.cnn_encoder import PCGEncoder
from app.models.finetune_model import PCGClassifier

from app.models.ecg_encoder import ECGEncoder
from app.models.seg_model import ECGSegmentationModel

from app.core.paths import (
    PCG_MODEL_PATH,
    ECG_MODEL_PATH
)

from app.core.device import DEVICE


class ModelRegistry:

    _pcg_model = None
    _ecg_model = None

    @classmethod
    def get_pcg_model(cls):

        if cls._pcg_model is None:

            encoder = PCGEncoder()

            model = PCGClassifier(encoder)

            state = torch.load(
                PCG_MODEL_PATH,
                map_location=DEVICE
            )

            model.load_state_dict(state)

            model.to(DEVICE)
            model.eval()

            cls._pcg_model = model

        return cls._pcg_model

    @classmethod
    def get_ecg_model(cls):

        if cls._ecg_model is None:

            model = ECGSegmentationModel(
                num_classes=4,
                freeze_encoder=False
            )

            state = torch.load(
                ECG_MODEL_PATH,
                map_location=DEVICE
            )

            model.load_state_dict(state)

            model.to(DEVICE)
            model.eval()

            cls._ecg_model = model

        return cls._ecg_model
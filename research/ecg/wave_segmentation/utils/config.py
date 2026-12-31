from pathlib import Path
import os

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]

class CFG:
    base_dir = str(EXPERIMENT_DIR)
    shards = str(EXPERIMENT_DIR / "dataset/ecg_ssl_dataset/*/train-*.tar")
    log_interval = 100
    save_interval = 1
    crop_size = 1500
    batch_size = 256
    num_workers = 8
    target_len = 3750
    seg_samples = 28418
    val_samples = 1512
    test_samples = 1812
    seg_shards = {
    "train": str(EXPERIMENT_DIR / "dataset/ecg_segmentation_dataset_final/train-*.tar"),
    "val": str(EXPERIMENT_DIR / "dataset/ecg_segmentation_dataset_final/val-*.tar"),
    "test": str(EXPERIMENT_DIR / "dataset/ecg_segmentation_dataset_final/test-*.tar")
    }
    num_classes = 4
    qrs_class = 2
    epochs = 50
    lr = 2e-4
    weight_decay = 1e-4
    temperature = 0.1
    train_samples = 1433961
    grad_clip = 0.5
    freeze_encoder = True
    device = "cuda"
    seed = 42
    patience = 5
    no_improve_epochs = 0
    min_delta = 1e-3
    warmup_epochs = 3
    encoder_lr = 1e-5
    head_lr = 1e-3
    unfreeze_schedule = {
    5: ["layer5"],
    8: ["layer4"],
    12: ["layer3"],
    15: ["layer2", "layer1"]
    }

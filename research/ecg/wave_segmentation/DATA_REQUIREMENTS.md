# ECG Wave Segmentation Data Requirements

Paths in this guide are relative to `research/ecg/wave_segmentation/`.

## Purpose

The model is designed for ECG segmentation and beat annotation, with a focus on extracting P-wave, QRS, and T-wave regions from ECG signals.

## Primary dataset structure

The model uses WebDataset TAR shards stored under:

- `dataset/ecg_segmentation_dataset_final/`
- `dataset/ecg_segmentation_dataset/`
- `dataset/ecg_segmentation_dataset_110/`
- `dataset/ecg_segmentation_dataset_v2/`
- `dataset/ecg_ssl_dataset/`
- `dataset/ecg_ssl_dataset_2/`

For inference and sample reporting, example data may also be found in:

- `dataset/shdb_af/`
- `dataset/ludb/`
- `dataset/qtdb/`
- `dataset/mitbih_af/`

## Dataset file types

The repository expects and consumes the following file types within the dataset directories:

- `.tar` — WebDataset shard archives containing samples. Each shard stores items such as `ecg.npy`, `mask.npy`, and optional metadata.
- `.npy` — NumPy serialized arrays used for raw ECG waveform data and segmentation masks.
- `.json` — JSON metadata files for individual samples or dataset metadata. Used for optional sample metadata and annotations.
- `.txt` — Plain text metadata or README files. Metadata text may be loaded during inference if `metadata.txt` is present inside a shard.
- `.md` — Documentation and dataset README files describing dataset sources and licensing.

## Expected input format

### Shard format

Each dataset split is packaged as `.tar` shards containing Numpy-serialized arrays and optional metadata.

For segmentation training and evaluation, the expected sample keys are:

- `ecg.npy` — the ECG waveform array
- `mask.npy` — the corresponding segmentation mask array

For inference and metadata inspection, sample archives may also include:

- `qrs_mask.npy` — additional QRS annotation mask
- `metadata.json` or `metadata.txt` — sample metadata

### ECG waveform format

- Array type: `float32` (loaded from `.npy` files)
- Expected shape before normalization: `(T,)` or `(C, T)`
- Final shape after preprocessing: `(1, T)`
- Typical target length: `3750` samples
- Normalization: z-score normalization is applied to raw ECG values

### Mask format

- Array type: integer labels (`int64` / `long`)
- Shape: `((T,))`
- Must match `ecg` length after trimming/padding

Masks encode segmentation classes such as:

- `0` — Background
- `1` — P-wave
- `2` — QRS
- `3` — T-wave

## Preprocessing rules

The segmentation data loader in `data/seg_dataset.py` performs the following steps:

1. Load the sample dictionary from `webdataset.WebDataset`
2. Convert `ecg.npy` and `mask.npy` to tensors
3. Ensure ECG has shape `(1, T)`
4. Fix length of both ECG and mask to `CFG.target_len`
   - `CFG.target_len = 3750`
   - longer signals are trimmed to the first 3750 samples
   - shorter signals are zero-padded at the end
5. Validate that:
   - ECG is 2D
   - mask is 1D
   - `ecg.shape[-1] == mask.shape[-1]`
   - no NaNs or infinities in ECG or mask

Samples failing validation are dropped from the dataset pipeline.

## Model input features

The model uses raw ECG waveform segments as input.

- Input tensor shape: `(batch, 1, 3750)`
- Data type: `torch.float32`
- Input is normalized by:
  - `ecg = (ecg - ecg.mean()) / (ecg.std() + 1e-8)`

## Dataset split patterns

Configured split patterns are defined in `utils/config.py`:

- Train shards: `dataset/ecg_segmentation_dataset_final/train-*.tar`
- Validation shards: `dataset/ecg_segmentation_dataset_final/val-*.tar`
- Test shards: `dataset/ecg_segmentation_dataset_final/test-*.tar`

The sample count configuration indicates:

- `seg_samples = 28418`
- `val_samples = 1512`
- `test_samples = 1812`

## SSL dataset usage

There is also an SSL dataset path used for self-supervised model training:

- `dataset/ecg_ssl_dataset/*/train-*.tar`

This dataset is not used by the supervised segmentation loader, but the repository maintains it for encoder pretraining.

## Related files and scripts

- `data/seg_dataset.py` — segmentation dataset loader and preprocessing
- `utils/config.py` — dataset paths, target lengths, batch size, and split definitions
- `inference.py` — inference pipeline, sample loading, and metadata handling
- `samples.py` — dataset shard discovery and sample counting logic
- `train_seg_2.py` — supervised segmentation training entry point
- `test_eva.py` — evaluation script for segmentation model performance
- `validate/` — dataset inspection and annotation validation guides

## Recommended data conventions

When adding or updating data for this model, follow these conventions:

- Store ECG waveform samples as `.npy` arrays inside WebDataset shards
- Keep ECG and mask lengths aligned
- Use `float32` for ECG values and integer labels for masks
- Use the four-class segmentation label scheme
- Create new shards with names that include `train-`, `val-`, or `test-`
- Place new shards under `dataset/ecg_segmentation_dataset_final/` for segmentation training

## Notes

- The model assumes 1D ECG waveform input, not multi-lead ECG arrays
- A 3750-sample fixed length is enforced by the loader
- For inference, extra mask or metadata keys may be present but are optional


import numpy as np
import random


class AudioAugmentations:
    """
    Controlled augmentations for PCG SSL training.
    Designed to preserve murmur characteristics while enforcing invariance.
    """

    def __init__(
        self,
        noise_std_range=(0.001, 0.01),
        shift_ratio=0.1,
        time_mask_ratio=0.5,
        apply_prob=0.8,
        seed=None
    ):
        self.noise_std_range = noise_std_range
        self.shift_ratio = shift_ratio
        self.time_mask_ratio = time_mask_ratio
        self.apply_prob = apply_prob

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

    # ---------------------------------------------------
    # AUDIO AUGMENTATIONS
    # ---------------------------------------------------

    def add_noise(self, y):
        """Add Gaussian noise (controlled amplitude)"""
        std = np.random.uniform(*self.noise_std_range)
        noise = np.random.randn(len(y)) * std
        return y + noise

    def time_shift(self, y):
        """Circular shift (phase invariance)"""
        max_shift = int(self.shift_ratio * len(y))
        if max_shift <= 0:
            return y
        shift = np.random.randint(0, max_shift)
        return np.roll(y, shift)

    def apply_audio(self, y):
        """
        Apply audio-level augmentations probabilistically
        """
        if random.random() < self.apply_prob:
            y = self.add_noise(y)

        if random.random() < self.apply_prob:
            y = self.time_shift(y)

        return y

    # ---------------------------------------------------
    # SPECTROGRAM AUGMENTATIONS
    # ---------------------------------------------------

    def time_mask(self, spec):
        """
        Mask along time axis (SpecAugment style)
        """
        t = spec.shape[-1]
        mask_size = int(self.time_mask_ratio * t)

        if mask_size <= 0 or t <= mask_size:
            return spec

        start = random.randint(0, t - mask_size)
        spec[:, start:start + mask_size] = 0
        return spec

    def apply_spec(self, spec):
        """
        Apply spectrogram-level augmentations
        """
        if random.random() < self.apply_prob:
            spec = self.time_mask(spec)

        return spec
    def set_time_mask_ratio(self, ratio):
        """Dynamically adjust masking strength"""
        self.time_mask_ratio = ratio


augmentor = AudioAugmentations()

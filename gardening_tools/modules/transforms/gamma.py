import numpy as np
import torch

from gardening_tools.functional.transforms.gamma import (
    numpy_gamma,
    torch_gamma,
    torch_gamma_batched,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_Gamma(BaseTransform):
    """
    WRAPPER FOR NNUNET AUGMENT GAMMA: https://github.com/MIC-DKFZ/batchgenerators/blob/8822a08a7dbfa4986db014e6a74b040778164ca6/batchgenerators/augmentations/color_augmentations.py
    """

    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        p_invert_image: float = 0.05,
        gamma_range=(0.5, 2.0),
        per_channel=True,
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.gamma_range = gamma_range
        self.p_invert_image = p_invert_image
        self.per_channel = per_channel
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(p_invert_image):
        # No parameters to retrieve
        do_invert = False
        if np.random.uniform() < p_invert_image:
            do_invert = True
        return do_invert

    def __gamma__(self, image, gamma_range, invert_image, per_channel):
        return numpy_gamma(
            image,
            gamma_range,
            invert_image,
            per_channel=per_channel,
            clip_to_input_range=self.clip_to_input_range,
        )

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            if np.random.uniform() < self.p_per_sample:
                do_invert = self.get_params(self.p_invert_image)
                data_dict[self.data_key][b] = self.__gamma__(
                    data_dict[self.data_key][b],
                    self.gamma_range,
                    do_invert,
                    per_channel=self.per_channel,
                )
        return data_dict


class Torch_Gamma(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_all_channel: float = 0.0,
        p_invert_image: float = 0.05,
        gamma_range=(0.5, 2.0),
        per_channel=True,
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_all_channel = p_all_channel
        self.gamma_range = gamma_range
        self.p_invert_image = p_invert_image
        self.per_channel = per_channel
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(p_invert_image):
        # No parameters to retrieve
        do_invert = False
        if np.random.uniform() < p_invert_image:
            do_invert = True
        return do_invert

    def __gamma__(self, image, gamma_range, invert_image, per_channel):
        return torch_gamma(
            image,
            gamma_range,
            invert_image,
            per_channel=per_channel,
            clip_to_input_range=self.clip_to_input_range,
        )

    def __call__(self, data_dict):
        if self.p_all_channel <= 0.0:
            return data_dict

        data = data_dict[self.data_key]
        if not self.batched:
            if np.random.uniform() < self.p_all_channel:
                do_invert = self.get_params(self.p_invert_image)
                data_dict[self.data_key] = self.__gamma__(
                    data,
                    self.gamma_range,
                    do_invert,
                    per_channel=self.per_channel,
                )
        else:
            B = data.shape[0]
            sel = np.flatnonzero(np.random.uniform(size=B) < self.p_all_channel)
            if len(sel) == 0:
                return data_dict

            invert_flags = np.random.uniform(size=len(sel)) < self.p_invert_image
            sample_elems = int(np.prod(data.shape[1:]))
            max_chunk = max(1, 16_777_216 // max(1, sample_elems))

            if len(sel) == B:
                for start in range(0, B, max_chunk):
                    end = min(B, start + max_chunk)
                    inv_chunk = invert_flags[start:end]
                    torch_gamma_batched(
                        data[start:end],
                        gamma_range=self.gamma_range,
                        invert_mask=inv_chunk if inv_chunk.any() else None,
                        per_channel=self.per_channel,
                        clip_to_input_range=self.clip_to_input_range,
                        inplace=True,
                    )
            else:
                for start in range(0, len(sel), max_chunk):
                    chunk = sel[start : start + max_chunk]
                    inv_chunk = invert_flags[start : start + max_chunk]
                    if len(chunk) == 1:
                        b0 = int(chunk[0])
                        data[b0] = self.__gamma__(
                            data[b0],
                            self.gamma_range,
                            bool(inv_chunk[0]),
                            per_channel=self.per_channel,
                        )
                    else:
                        if data.device.type == "cuda":
                            idx_t = (
                                torch.as_tensor(chunk, dtype=torch.long)
                                .pin_memory()
                                .to(device=data.device, non_blocking=True)
                            )
                        else:
                            idx_t = torch.as_tensor(chunk, device=data.device, dtype=torch.long)
                        sub = data.index_select(0, idx_t)
                        torch_gamma_batched(
                            sub,
                            gamma_range=self.gamma_range,
                            invert_mask=inv_chunk if inv_chunk.any() else None,
                            per_channel=self.per_channel,
                            clip_to_input_range=self.clip_to_input_range,
                            inplace=True,
                        )
                        data.index_copy_(0, idx_t, sub)
        return data_dict

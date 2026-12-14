from collections import defaultdict
from typing import Tuple

import numpy as np
import torch

from gardening_tools.functional.transforms.blur import (
    numpy_blur,
    torch_blur,
    torch_blur_grouped,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_Blur(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        p_per_channel: float = 0.5,
        sigma=(0.5, 1.0),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.p_per_channel = p_per_channel
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(sigma: Tuple[float]):
        sigma = np.random.uniform(*sigma)
        return sigma

    def __blur__(self, image, sigma):
        for c in range(image.shape[0]):
            if np.random.uniform() < self.p_per_channel:
                image[c] = numpy_blur(
                    image[c], sigma, clip_to_input_range=self.clip_to_input_range
                )
        return image

    def __call__(self, packed_data_dict=None, **unpacked_data_dict):
        data_dict = packed_data_dict if packed_data_dict else unpacked_data_dict
        assert (
            len(data_dict[self.data_key].shape) == 5
            or len(data_dict[self.data_key].shape) == 4
        ), (
            f"Incorrect data size or shape.\
            \nShould be (b, c, x, y, z) or (b, c, x, y) and is: {data_dict[self.data_key].shape}"
        )

        for b in range(data_dict[self.data_key].shape[0]):
            if np.random.uniform() < self.p_per_sample:
                sigma = self.get_params(self.sigma)
                data_dict[self.data_key][b] = self.__blur__(
                    data_dict[self.data_key][b], sigma
                )
        return data_dict


class Torch_Blur(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        sigma=(0.5, 1.0),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(sigma: Tuple[float]):
        sigma = np.random.uniform(*sigma)
        return sigma

    def __blur__(self, image, sigma):
        image = torch_blur(image, sigma, clip_to_input_range=self.clip_to_input_range)
        return image

    def __call__(self, data_dict):
        if self.p_per_channel <= 0.0:
            return data_dict

        data = data_dict[self.data_key]
        if not self.batched:
            for c in range(data.shape[0]):
                if np.random.uniform() < self.p_per_channel:
                    sigma = self.get_params(self.sigma)
                    data[c] = self.__blur__(data[c], sigma)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            sigmas = np.random.uniform(self.sigma[0], self.sigma[1], size=len(sel))
            groups = defaultdict(list)
            for idx, s in zip(sel.tolist(), sigmas.tolist()):
                ksize = int(2 * round(3 * s) + 1)
                if ksize % 2 == 0:
                    ksize += 1
                groups[ksize].append((idx, s))

            vol_elems = int(np.prod(spatial_shape))
            # For 3D volumes, blur_3D uses a zero-copy hybrid path with only 2x volume memory (32 MB for 160^3)
            # and avoids cuDNN's grouped conv3d workspace; for 2D batches, group all samples sharing kernel_size.
            max_chunk = 1 if len(spatial_shape) == 3 else max(1, 16_777_216 // max(1, vol_elems))
            flat = data.reshape(total, *spatial_shape)

            for ksize, items in groups.items():
                for start in range(0, len(items), max_chunk):
                    chunk = items[start : start + max_chunk]
                    chunk_indices = [it[0] for it in chunk]
                    chunk_sigmas = [it[1] for it in chunk]
                    if len(chunk_indices) == 1:
                        i0 = chunk_indices[0]
                        flat[i0] = self.__blur__(flat[i0], chunk_sigmas[0])
                    else:
                        if data.device.type == "cuda":
                            idx_t = torch.tensor(
                                chunk_indices, dtype=torch.long, pin_memory=True
                            ).to(device=data.device, non_blocking=True)
                        else:
                            idx_t = torch.tensor(
                                chunk_indices, device=data.device, dtype=torch.long
                            )
                        sub = flat.index_select(0, idx_t)
                        out = torch_blur_grouped(
                            sub,
                            chunk_sigmas,
                            kernel_size=ksize,
                            clip_to_input_range=self.clip_to_input_range,
                        )
                        flat.index_copy_(0, idx_t, out)
            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)
        return data_dict

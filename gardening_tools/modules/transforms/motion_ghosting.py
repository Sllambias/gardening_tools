from collections import defaultdict
from typing import Tuple

import numpy as np
import torch

from gardening_tools.functional.transforms.motion_ghosting import (
    numpy_motion_ghosting,
    torch_motion_ghosting,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_MotionGhosting(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        alpha=(0.85, 0.95),
        num_reps=(2, 5),
        axes=(0, 3),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.alpha = alpha
        self.num_reps = num_reps
        self.axes = axes
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(
        alpha: Tuple[float], num_reps: Tuple[float], axes: Tuple[float]
    ) -> Tuple[float]:
        alpha = np.random.uniform(*alpha)
        num_reps = np.random.randint(*num_reps)
        axis = np.random.randint(*axes)
        return alpha, num_reps, axis

    def __motionGhosting__(self, image, alpha, num_reps, axis):
        image = numpy_motion_ghosting(
            image=image,
            alpha=alpha,
            num_reps=num_reps,
            axis=axis,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            for c in range(data_dict[self.data_key][b].shape[0]):
                if np.random.uniform() < self.p_per_sample:
                    alpha, num_reps, axis = self.get_params(
                        self.alpha, self.num_reps, self.axes
                    )
                    data_dict[self.data_key][b, c] = self.__motionGhosting__(
                        data_dict[self.data_key][b, c], alpha, num_reps, axis
                    )
        return data_dict


def _torch_motion_ghosting_batched(
    images: torch.Tensor,
    alphas: list[float],
    num_reps: int,
    axis: int,
    clip_to_input_range: bool,
) -> torch.Tensor:
    orig_dtype = images.dtype
    if orig_dtype == torch.bfloat16:
        images = images.float()

    fft_dims = tuple(range(1, images.ndim))
    img_min = images.amin(dim=fft_dims, keepdim=True)
    img_max = images.amax(dim=fft_dims, keepdim=True) if clip_to_input_range else None
    offset = torch.clamp_max(img_min, 0).neg()

    kspace = torch.fft.fftn(images + offset, dim=fft_dims)
    if images.device.type == "cuda":
        alpha_t = (
            torch.tensor(alphas, dtype=images.dtype, pin_memory=True)
            .to(device=images.device, non_blocking=True)
            .view(images.shape[0], *([1] * (images.ndim - 1)))
        )
    else:
        alpha_t = torch.tensor(alphas, device=images.device, dtype=images.dtype).view(
            images.shape[0], *([1] * (images.ndim - 1))
        )
    slc = [slice(None)] * images.ndim
    slc[1 + axis] = slice(0, -1, num_reps)
    kspace[tuple(slc)].mul_(alpha_t)

    result = torch.abs(torch.fft.ifftn(kspace, dim=fft_dims)) - offset
    if clip_to_input_range:
        result = torch.clamp(result, min=img_min, max=img_max)
    if orig_dtype == torch.bfloat16:
        result = result.to(dtype=orig_dtype)
    return result


class Torch_MotionGhosting(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        alpha=(0.85, 0.95),
        num_reps=(2, 5),
        axes=(0, 3),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.alpha = alpha
        self.num_reps = num_reps
        self.axes = axes
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(
        alpha: Tuple[float], num_reps: Tuple[float], axes: Tuple[float]
    ) -> Tuple[float]:
        alpha = np.random.uniform(*alpha)
        num_reps = np.random.randint(*num_reps)
        axis = np.random.randint(*axes)
        return alpha, num_reps, axis

    def __motionGhosting__(self, image, alpha, num_reps, axis):
        image = torch_motion_ghosting(
            image=image,
            alpha=alpha,
            num_reps=num_reps,
            axis=axis,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        if self.p_per_channel <= 0.0:
            return data_dict

        data = data_dict[self.data_key]
        if not self.batched:
            for c in range(data.shape[0]):
                if np.random.uniform() < self.p_per_channel:
                    alpha, num_reps, axis = self.get_params(
                        self.alpha, self.num_reps, self.axes
                    )
                    data[c] = self.__motionGhosting__(data[c], alpha, num_reps, axis)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            alphas = np.random.uniform(self.alpha[0], self.alpha[1], size=len(sel))
            reps = np.random.randint(self.num_reps[0], self.num_reps[1], size=len(sel))
            axes = np.random.randint(self.axes[0], self.axes[1], size=len(sel))
            groups = defaultdict(list)
            for idx, a, r, ax in zip(
                sel.tolist(), alphas.tolist(), reps.tolist(), axes.tolist()
            ):
                groups[(ax, r)].append((idx, a))

            vol_elems = int(np.prod(spatial_shape))
            max_chunk = max(1, 4_194_304 // max(1, vol_elems))
            flat = data.reshape(total, *spatial_shape)

            for (ax, r), items in groups.items():
                for start in range(0, len(items), max_chunk):
                    chunk = items[start : start + max_chunk]
                    if len(chunk) == 1:
                        i0, a0 = chunk[0]
                        flat[i0] = self.__motionGhosting__(flat[i0], a0, r, ax)
                    else:
                        if data.device.type == "cuda":
                            idx_t = torch.tensor(
                                [it[0] for it in chunk], dtype=torch.long, pin_memory=True
                            ).to(device=data.device, non_blocking=True)
                        else:
                            idx_t = torch.tensor(
                                [it[0] for it in chunk], device=data.device, dtype=torch.long
                            )
                        sub = flat.index_select(0, idx_t)
                        out = _torch_motion_ghosting_batched(
                            sub,
                            [it[1] for it in chunk],
                            num_reps=r,
                            axis=ax,
                            clip_to_input_range=self.clip_to_input_range,
                        )
                        flat.index_copy_(0, idx_t, out)

            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)
        return data_dict

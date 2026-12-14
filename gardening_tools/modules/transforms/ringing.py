from collections import defaultdict

import numpy as np
import torch

from gardening_tools.functional.transforms.ringing import (
    numpy_gibbs_ringing,
    torch_gibbs_ringing,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_GibbsRinging(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        cut_freq=(96, 129),
        axes=(0, 3),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.cut_freq = cut_freq
        self.axes = axes
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(cut_freq, axes):
        cut_freq = np.random.randint(*cut_freq)
        axis = np.random.randint(*axes)
        return cut_freq, axis

    def __gibbsRinging__(self, image, num_sample, axis):
        image = numpy_gibbs_ringing(
            image,
            num_sample=num_sample,
            axis=axis,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            for c in range(data_dict[self.data_key][b].shape[0]):
                if np.random.uniform() < self.p_per_sample:
                    cut_freq, axis = self.get_params(self.cut_freq, self.axes)
                    data_dict[self.data_key][b, c] = self.__gibbsRinging__(
                        data_dict[self.data_key][b, c], cut_freq, axis
                    )
        return data_dict


def _torch_gibbs_ringing_batched_axis(
    images: torch.Tensor,
    cut_freqs: list[int],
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

    kspace = torch.fft.fftshift(
        torch.fft.fftn(images + offset, dim=fft_dims), dim=fft_dims
    )

    S = images.shape[1 + axis]
    c = S // 2
    if images.device.type == "cuda":
        halves = (
            torch.tensor([cf // 2 for cf in cut_freqs], dtype=torch.long, pin_memory=True)
            .to(device=images.device, non_blocking=True)
            .unsqueeze(1)
        )
    else:
        halves = torch.tensor(
            [cf // 2 for cf in cut_freqs], device=images.device, dtype=torch.long
        ).unsqueeze(1)
    coords = torch.arange(S, device=images.device, dtype=torch.long).unsqueeze(0)
    keep = (coords >= (c - halves)) & (coords < (c + halves))
    view_shape = [images.shape[0]] + [1] * (images.ndim - 1)
    view_shape[1 + axis] = S
    kspace.mul_(keep.view(*view_shape))

    result = torch.fft.ifftn(
        torch.fft.ifftshift(kspace, dim=fft_dims), dim=fft_dims
    ).abs()
    result = result - offset
    if clip_to_input_range:
        result = torch.clamp(result, min=img_min, max=img_max)
    if orig_dtype == torch.bfloat16:
        result = result.to(dtype=orig_dtype)
    return result


class Torch_GibbsRinging(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        cut_freq=(96, 129),
        axes=(0, 3),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.cut_freq = cut_freq
        self.axes = axes
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(cut_freq, axes):
        cut_freq = np.random.randint(*cut_freq)
        axis = np.random.randint(*axes)
        return cut_freq, axis

    def __gibbsRinging__(self, image, num_sample, axis):
        image = torch_gibbs_ringing(
            image,
            num_sample=num_sample,
            axes=[axis],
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
                    cut_freq, axis = self.get_params(self.cut_freq, self.axes)
                    data[c] = self.__gibbsRinging__(data[c], cut_freq, axis)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            cut_freqs = np.random.randint(self.cut_freq[0], self.cut_freq[1], size=len(sel))
            axes = np.random.randint(self.axes[0], self.axes[1], size=len(sel))
            groups = defaultdict(list)
            for idx, cf, ax in zip(sel.tolist(), cut_freqs.tolist(), axes.tolist()):
                groups[ax].append((idx, cf))

            vol_elems = int(np.prod(spatial_shape))
            # 3D complex64 FFT uses ~144 MB per 160^3 volume and already saturates GPU SMs;
            # cap FFT chunk to 4M elements so 2D batches (e.g. 224^2) batch ~80 images while 3D stays memory-lean.
            max_chunk = max(1, 4_194_304 // max(1, vol_elems))
            flat = data.reshape(total, *spatial_shape)

            for ax, items in groups.items():
                for start in range(0, len(items), max_chunk):
                    chunk = items[start : start + max_chunk]
                    if len(chunk) == 1:
                        i0, cf0 = chunk[0]
                        flat[i0] = self.__gibbsRinging__(flat[i0], cf0, ax)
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
                        out = _torch_gibbs_ringing_batched_axis(
                            sub,
                            [it[1] for it in chunk],
                            axis=ax,
                            clip_to_input_range=self.clip_to_input_range,
                        )
                        flat.index_copy_(0, idx_t, out)

            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)

        return data_dict

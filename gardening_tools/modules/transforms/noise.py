from typing import Tuple

import numpy as np
import torch

from gardening_tools.functional.transforms.noise import (
    numpy_additive_noise,
    numpy_multiplicative_noise,
    torch_additive_noise,
    torch_additive_noise_batched,
    torch_multiplicative_noise,
    torch_multiplicative_noise_batched,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_AdditiveNoise(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        mean=(0.0, 0.0),
        sigma=(1e-3, 1e-4),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.mean = mean
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(mean: Tuple[float], sigma: Tuple[float]) -> Tuple[float]:
        mean = float(np.random.uniform(*mean))
        sigma = float(np.random.uniform(*sigma))
        return mean, sigma

    def __additiveNoise__(self, image, mean, sigma):
        image = numpy_additive_noise(
            image=image,
            mean=mean,
            sigma=sigma,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            for c in range(data_dict[self.data_key][b].shape[0]):
                mean, sigma = self.get_params(self.mean, self.sigma)
                if np.random.uniform() < self.p_per_sample:
                    data_dict[self.data_key][b, c] = self.__additiveNoise__(
                        data_dict[self.data_key][b, c], mean, sigma
                    )
        return data_dict


class Numpy_MultiplicativeNoise(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        mean=(0.0, 0.0),
        sigma=(1e-3, 1e-4),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.mean = mean
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(mean: Tuple[float], sigma: Tuple[float]) -> Tuple[float]:
        mean = float(np.random.uniform(*mean))
        sigma = float(np.random.uniform(*sigma))
        return mean, sigma

    def __multiplicativeNoise__(self, image, mean, sigma):
        image = numpy_multiplicative_noise(
            image=image,
            mean=mean,
            sigma=sigma,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            for c in range(data_dict[self.data_key][b].shape[0]):
                if np.random.uniform() < self.p_per_sample:
                    mean, sigma = self.get_params(self.mean, self.sigma)
                    data_dict[self.data_key][b, c] = self.__multiplicativeNoise__(
                        data_dict[self.data_key][b, c], mean, sigma
                    )
        return data_dict


def _sample_noise_params(mean_range, sigma_range, count, spatial_ndim, device, dtype):
    param_shape = (count,) + (1,) * spatial_ndim
    m_lo, m_hi = float(mean_range[0]), float(mean_range[1])
    s_lo, s_hi = float(sigma_range[0]), float(sigma_range[1])
    if m_lo == m_hi:
        means = torch.full(param_shape, m_lo, device=device, dtype=dtype)
    else:
        means = (torch.rand(param_shape, device=device, dtype=torch.float32) * (m_hi - m_lo) + m_lo).to(dtype)
    if s_lo == s_hi:
        sigmas = torch.full(param_shape, s_lo, device=device, dtype=dtype)
    else:
        sigmas = (torch.rand(param_shape, device=device, dtype=torch.float32) * (s_hi - s_lo) + s_lo).to(dtype)
    return means, sigmas


class Torch_AdditiveNoise(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        mean=(0.0, 0.0),
        sigma=(1e-3, 1e-4),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.mean = mean
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(mean: Tuple[float], sigma: Tuple[float]) -> Tuple[float]:
        mean = float(np.random.uniform(*mean))
        sigma = float(np.random.uniform(*sigma))
        return mean, sigma

    def __additiveNoise__(self, image, mean, sigma):
        image = torch_additive_noise(
            image=image,
            mean=mean,
            sigma=sigma,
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
                    mean, sigma = self.get_params(self.mean, self.sigma)
                    data[c] = self.__additiveNoise__(data[c], mean, sigma)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
            spatial_ndim = len(spatial_shape)
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            vol_elems = int(np.prod(spatial_shape))
            max_chunk = max(1, 8_388_608 // max(1, vol_elems))
            flat = data.reshape(total, *spatial_shape)

            if len(sel) == total and data.is_contiguous():
                for start in range(0, total, max_chunk):
                    end = min(total, start + max_chunk)
                    means, sigmas = _sample_noise_params(
                        self.mean, self.sigma, end - start, spatial_ndim, data.device, data.dtype
                    )
                    torch_additive_noise_batched(
                        flat[start:end],
                        means,
                        sigmas,
                        clip_to_input_range=self.clip_to_input_range,
                        inplace=True,
                    )
            else:
                for start in range(0, len(sel), max_chunk):
                    chunk = sel[start : start + max_chunk]
                    if len(chunk) == 1:
                        i0 = int(chunk[0])
                        mean, sigma = self.get_params(self.mean, self.sigma)
                        flat[i0] = self.__additiveNoise__(flat[i0], mean, sigma)
                    else:
                        if data.device.type == "cuda":
                            idx_t = (
                                torch.as_tensor(chunk, dtype=torch.long)
                                .pin_memory()
                                .to(device=data.device, non_blocking=True)
                            )
                        else:
                            idx_t = torch.as_tensor(chunk, device=data.device, dtype=torch.long)
                        sub = flat.index_select(0, idx_t)
                        means, sigmas = _sample_noise_params(
                            self.mean, self.sigma, len(chunk), spatial_ndim, data.device, data.dtype
                        )
                        torch_additive_noise_batched(
                            sub,
                            means,
                            sigmas,
                            clip_to_input_range=self.clip_to_input_range,
                            inplace=True,
                        )
                        flat.index_copy_(0, idx_t, sub)
            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)

        return data_dict


class Torch_MultiplicativeNoise(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        mean=(0.0, 0.0),
        sigma=(1e-3, 1e-4),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.mean = mean
        self.sigma = sigma
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(mean: Tuple[float], sigma: Tuple[float]) -> Tuple[float]:
        mean = float(np.random.uniform(*mean))
        sigma = float(np.random.uniform(*sigma))
        return mean, sigma

    def __multiplicativeNoise__(self, image, mean, sigma):
        image = torch_multiplicative_noise(
            image=image,
            mean=mean,
            sigma=sigma,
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
                    mean, sigma = self.get_params(self.mean, self.sigma)
                    data[c] = self.__multiplicativeNoise__(data[c], mean, sigma)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
            spatial_ndim = len(spatial_shape)
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            vol_elems = int(np.prod(spatial_shape))
            max_chunk = max(1, 8_388_608 // max(1, vol_elems))
            flat = data.reshape(total, *spatial_shape)

            if len(sel) == total and data.is_contiguous():
                for start in range(0, total, max_chunk):
                    end = min(total, start + max_chunk)
                    means, sigmas = _sample_noise_params(
                        self.mean, self.sigma, end - start, spatial_ndim, data.device, data.dtype
                    )
                    torch_multiplicative_noise_batched(
                        flat[start:end],
                        means,
                        sigmas,
                        clip_to_input_range=self.clip_to_input_range,
                        inplace=True,
                    )
            else:
                for start in range(0, len(sel), max_chunk):
                    chunk = sel[start : start + max_chunk]
                    if len(chunk) == 1:
                        i0 = int(chunk[0])
                        mean, sigma = self.get_params(self.mean, self.sigma)
                        flat[i0] = self.__multiplicativeNoise__(flat[i0], mean, sigma)
                    else:
                        if data.device.type == "cuda":
                            idx_t = (
                                torch.as_tensor(chunk, dtype=torch.long)
                                .pin_memory()
                                .to(device=data.device, non_blocking=True)
                            )
                        else:
                            idx_t = torch.as_tensor(chunk, device=data.device, dtype=torch.long)
                        sub = flat.index_select(0, idx_t)
                        means, sigmas = _sample_noise_params(
                            self.mean, self.sigma, len(chunk), spatial_ndim, data.device, data.dtype
                        )
                        torch_multiplicative_noise_batched(
                            sub,
                            means,
                            sigmas,
                            clip_to_input_range=self.clip_to_input_range,
                            inplace=True,
                        )
                        flat.index_copy_(0, idx_t, sub)
            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)
        return data_dict

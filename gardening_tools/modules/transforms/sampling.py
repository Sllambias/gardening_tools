from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from gardening_tools.functional.transforms.sampling import (
    numpy_simulate_lowres,
    torch_resize,
    torch_simulate_lowres,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Torch_Resize(BaseTransform):
    def __init__(
        self,
        data_key: str = "image",
        target_size: list = [],
        clip_to_input_range: bool = False,
        antialias: bool = False,
        mode: str = None,
    ):
        self.target_size = target_size
        self.data_key = data_key
        self.clip_to_input_range = clip_to_input_range
        self.antialias = antialias
        self.mode = mode

    @staticmethod
    def get_params():
        # No parameters to retrieve
        pass

    def __resize__(self, data_dict):
        data_dict[self.data_key] = torch_resize(
            data_dict[self.data_key],
            target_size=self.target_size,
            clip_to_input_range=self.clip_to_input_range,
            antialias=self.antialias,
            mode=self.mode,
        )
        return data_dict

    def __call__(self, data_dict):
        data_dict = self.__resize__(data_dict)
        return data_dict


class Numpy_SimulateLowres(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        p_per_channel: float = 0.5,
        p_per_axis: float = 0.33,
        zoom_range=(0.5, 1.0),
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.p_per_channel = p_per_channel
        self.p_per_axis = p_per_axis
        self.zoom_range = zoom_range
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params(zoom_range, shape, p_per_axis):
        if isinstance(shape, (list, tuple)):
            shape = np.array(shape)
        zoom = np.random.uniform(*zoom_range)
        dim = len(shape)
        zoomed_shape = np.round(shape * zoom).astype(int)
        for i in range(dim):
            if np.random.uniform() < p_per_axis:
                shape[i] = zoomed_shape[i]
        return shape

    def __simulatelowres__(self, image, target_shape):
        image = numpy_simulate_lowres(
            image,
            target_shape=target_shape,
            clip_to_input_range=self.clip_to_input_range,
        )
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            if np.random.uniform() < self.p_per_sample:
                for c in range(data_dict[self.data_key][b].shape[0]):
                    if np.random.uniform() < self.p_per_channel:
                        target_shape = self.get_params(
                            self.zoom_range,
                            data_dict[self.data_key][b, c].shape,
                            self.p_per_axis,
                        )
                        data_dict[self.data_key][b, c] = self.__simulatelowres__(
                            data_dict[self.data_key][b, c], target_shape
                        )
        return data_dict


class Torch_SimulateLowres(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        p_per_axis: float = 0.33,
        zoom_range=(0.5, 1.0),
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.p_per_axis = p_per_axis
        self.zoom_range = zoom_range
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params(zoom_range, shape, p_per_axis):
        if isinstance(shape, (list, tuple)):
            shape = np.array(shape)
        zoom = np.random.uniform(*zoom_range)
        dim = len(shape)
        zoomed_shape = np.round(shape * zoom).astype(int)
        for i in range(dim):
            if np.random.uniform() < p_per_axis:
                shape[i] = zoomed_shape[i]
        return shape

    def __simulatelowres__(self, image, target_shape):
        image = torch_simulate_lowres(
            image,
            target_shape=target_shape,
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
                    target_shape = self.get_params(
                        self.zoom_range,
                        data[c].shape,
                        self.p_per_axis,
                    )
                    data[c] = self.__simulatelowres__(data[c], target_shape)
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = tuple(data.shape[2:])
            total = B * C
            sel = np.flatnonzero(np.random.uniform(size=total) < self.p_per_channel)
            if len(sel) == 0:
                return data_dict

            groups = defaultdict(list)
            for idx in sel.tolist():
                target_shape = tuple(
                    int(x)
                    for x in self.get_params(
                        self.zoom_range, spatial_shape, self.p_per_axis
                    )
                )
                if target_shape != spatial_shape:
                    groups[target_shape].append(idx)

            if not groups:
                return data_dict

            ndim = len(spatial_shape)
            mode_down = "nearest-exact"
            mode_up = "bicubic" if ndim == 2 else "trilinear"
            flat = data.reshape(total, *spatial_shape)

            for target_shape, indices in groups.items():
                if len(indices) == 1:
                    i0 = indices[0]
                    flat[i0] = self.__simulatelowres__(flat[i0], target_shape)
                else:
                    if data.device.type == "cuda":
                        idx_t = torch.tensor(
                            indices, dtype=torch.long, pin_memory=True
                        ).to(device=data.device, non_blocking=True)
                    else:
                        idx_t = torch.tensor(indices, device=data.device, dtype=torch.long)
                    sub = flat.index_select(0, idx_t)
                    if self.clip_to_input_range:
                        reduce_dims = tuple(range(1, sub.ndim))
                        img_min = sub.amin(dim=reduce_dims, keepdim=True)
                        img_max = sub.amax(dim=reduce_dims, keepdim=True)
                    work = sub.float().unsqueeze(1)
                    down = F.interpolate(work, size=target_shape, mode=mode_down)
                    up = F.interpolate(
                        down, size=spatial_shape, mode=mode_up, align_corners=False
                    ).squeeze(1)
                    if self.clip_to_input_range:
                        up = torch.clamp(
                            up,
                            min=img_min.to(dtype=up.dtype),
                            max=img_max.to(dtype=up.dtype),
                        )
                    flat.index_copy_(0, idx_t, up.to(dtype=data.dtype))

            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)

        return data_dict

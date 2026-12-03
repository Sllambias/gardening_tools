import numpy as np
import torch

from gardening_tools.functional.transforms.bias_field import (
    numpy_bias_field,
    torch_bias_field,
    torch_bias_field_batched,
)
from gardening_tools.modules.transforms.BaseTransform import BaseTransform


class Numpy_BiasField(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_sample: float = 1.0,
        clip_to_input_range=False,
    ):
        self.data_key = data_key
        self.p_per_sample = p_per_sample
        self.clip_to_input_range = clip_to_input_range

    @staticmethod
    def get_params():
        # No parameters to retrieve
        pass

    def __biasField__(self, image):
        image = numpy_bias_field(image, clip_to_input_range=self.clip_to_input_range)
        return image

    def __call__(self, data_dict):
        for b in range(data_dict[self.data_key].shape[0]):
            for c in range(data_dict[self.data_key][b].shape[0]):
                if np.random.uniform() < self.p_per_sample:
                    data_dict[self.data_key][b, c] = self.__biasField__(
                        data_dict[self.data_key][b, c]
                    )
        return data_dict


class Torch_BiasField(BaseTransform):
    def __init__(
        self,
        data_key="image",
        p_per_channel: float = 0.0,
        clip_to_input_range=False,
        batched: bool = True,
    ):
        self.data_key = data_key
        self.p_per_channel = p_per_channel
        self.clip_to_input_range = clip_to_input_range
        self.batched = batched

    @staticmethod
    def get_params():
        # No parameters to retrieve
        pass

    def __biasField__(self, image):
        image = torch_bias_field(image, clip_to_input_range=self.clip_to_input_range)
        return image

    def __call__(self, data_dict):
        if self.p_per_channel <= 0.0:
            return data_dict

        data = data_dict[self.data_key]
        if not self.batched:
            for c in range(data.shape[0]):
                if np.random.uniform() < self.p_per_channel:
                    data[c] = self.__biasField__(data[c])
        else:
            B, C = data.shape[0], data.shape[1]
            spatial_shape = data.shape[2:]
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
                    torch_bias_field_batched(
                        flat[start:end],
                        clip_to_input_range=self.clip_to_input_range,
                        inplace=True,
                    )
            else:
                for start in range(0, len(sel), max_chunk):
                    chunk = sel[start : start + max_chunk]
                    if len(chunk) == 1:
                        i0 = int(chunk[0])
                        flat[i0] = self.__biasField__(flat[i0])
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
                        torch_bias_field_batched(
                            sub,
                            clip_to_input_range=self.clip_to_input_range,
                            inplace=True,
                        )
                        flat.index_copy_(0, idx_t, sub)
            if flat.data_ptr() != data.data_ptr():
                data_dict[self.data_key] = flat.view(B, C, *spatial_shape)
        return data_dict

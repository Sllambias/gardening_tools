import numpy as np
import torch


# Stolen from Batchgenerators to avoid import error caused by deprecated modules imported in
# Batchgenerators.
def numpy_gamma(
    data_sample,
    gamma_range=(0.5, 2),
    invert_image=False,
    epsilon=1e-7,
    per_channel=False,
    clip_to_input_range=False,
):
    if invert_image:
        data_sample = -data_sample

    if not per_channel:
        if np.random.random() < 0.5 and gamma_range[0] < 1:
            gamma = np.random.uniform(gamma_range[0], 1)
        else:
            gamma = np.random.uniform(max(gamma_range[0], 1), gamma_range[1])
        img_min = data_sample.min()
        img_max = data_sample.max()
        img_range = img_max - img_min
        data_sample = (
            np.power(((data_sample - img_min) / float(img_range + epsilon)), gamma)
            * img_range
            + img_min
        )
        if clip_to_input_range:
            data_sample = np.clip(data_sample, a_min=img_min, a_max=img_max)
    else:
        for c in range(data_sample.shape[0]):
            if np.random.random() < 0.5 and gamma_range[0] < 1:
                gamma = np.random.uniform(gamma_range[0], 1)
            else:
                gamma = np.random.uniform(max(gamma_range[0], 1), gamma_range[1])
            img_min = data_sample[c].min()
            img_max = data_sample[c].max()
            img_range = img_max - img_min
            data_sample[c] = (
                np.power(
                    ((data_sample[c] - img_min) / float(img_range + epsilon)), gamma
                )
                * float(img_range + epsilon)
                + img_min
            )
            if clip_to_input_range:
                data_sample[c] = np.clip(data_sample[c], a_min=img_min, a_max=img_max)
    if invert_image:
        data_sample = -data_sample
    return data_sample


def _sample_gamma_values(gamma_range, shape, device, dtype):
    lo, hi = float(gamma_range[0]), float(gamma_range[1])
    u = torch.rand(shape, device=device, dtype=torch.float32)
    if lo < 1.0:
        branch = torch.rand(shape, device=device, dtype=torch.float32) < 0.5
        low_gamma = u * (1.0 - lo) + lo
        high_gamma = u * (hi - 1.0) + 1.0
        gamma = torch.where(branch, low_gamma, high_gamma)
    else:
        gamma = u * (hi - lo) + lo
    return gamma.to(dtype=dtype)


def torch_gamma(
    image: torch.Tensor,
    gamma_range=(0.5, 2),
    invert_image=False,
    epsilon=1e-7,
    per_channel=False,
    clip_to_input_range=False,
) -> torch.Tensor:
    if invert_image:
        image = -image

    if not per_channel:
        if np.random.random() < 0.5 and gamma_range[0] < 1:
            gamma = np.random.uniform(gamma_range[0], 1.0)
        else:
            gamma = np.random.uniform(max(gamma_range[0], 1.0), gamma_range[1])

        img_min = image.min()
        img_max = image.max()
        img_range = img_max - img_min

        image = (
            torch.pow(((image - img_min) / (img_range + epsilon)).clamp_min(0.0), gamma) * img_range
            + img_min
        )

        if clip_to_input_range:
            image = torch.clamp(image, min=img_min, max=img_max)
    else:
        reduce_dims = tuple(range(1, image.ndim))
        gamma_shape = (image.shape[0],) + (1,) * (image.ndim - 1)
        gamma = _sample_gamma_values(gamma_range, gamma_shape, image.device, image.dtype)

        img_min = image.amin(dim=reduce_dims, keepdim=True)
        img_max = image.amax(dim=reduce_dims, keepdim=True)
        img_range = img_max - img_min

        image = (
            torch.pow(((image - img_min) / (img_range + epsilon)).clamp_min(0.0), gamma)
            * (img_range + epsilon)
            + img_min
        )

        if clip_to_input_range:
            image = torch.clamp(image, min=img_min, max=img_max)

    if invert_image:
        image = -image
    return image


def torch_gamma_batched(
    images: torch.Tensor,
    gamma_range=(0.5, 2),
    invert_mask=None,
    epsilon=1e-7,
    per_channel=False,
    clip_to_input_range=False,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Batched gamma transform for `(K, C, *spatial)` tensors with zero CUDA-CPU syncs.
    """
    K, C = images.shape[0], images.shape[1]
    spatial_ndim = images.ndim - 2
    device, dtype = images.device, images.dtype

    if invert_mask is not None:
        if isinstance(invert_mask, torch.Tensor):
            inv_1d = invert_mask.to(device=device, dtype=torch.bool, non_blocking=True)
        elif device.type == "cuda":
            inv_1d = (
                torch.as_tensor(invert_mask, dtype=torch.bool)
                .pin_memory()
                .to(device=device, non_blocking=True)
            )
        else:
            inv_1d = torch.as_tensor(invert_mask, device=device, dtype=torch.bool)
        inv = inv_1d.view(K, *([1] * (images.ndim - 1)))
        sign = torch.where(inv, -1.0, 1.0).to(dtype=dtype)
        if inplace:
            images.mul_(sign)
            work = images
        else:
            work = images * sign
    else:
        work = images

    if per_channel:
        reduce_dims = tuple(range(2, work.ndim))
        gamma_shape = (K, C) + (1,) * spatial_ndim
    else:
        reduce_dims = tuple(range(1, work.ndim))
        gamma_shape = (K, 1) + (1,) * spatial_ndim

    gamma = _sample_gamma_values(gamma_range, gamma_shape, device, dtype)
    img_min = work.amin(dim=reduce_dims, keepdim=True)
    img_max = work.amax(dim=reduce_dims, keepdim=True)
    img_range = img_max - img_min
    denom = img_range + epsilon
    scale = denom if per_channel else img_range

    if inplace:
        work.sub_(img_min).div_(denom).clamp_min_(0.0).pow_(gamma).mul_(scale).add_(img_min)
        if clip_to_input_range:
            work.clamp_(min=img_min, max=img_max)
        if invert_mask is not None:
            work.mul_(sign)
        return work

    out = torch.pow(((work - img_min) / denom).clamp_min(0.0), gamma) * scale + img_min
    if clip_to_input_range:
        out = torch.clamp(out, min=img_min, max=img_max)
    if invert_mask is not None:
        out = out * sign
    return out

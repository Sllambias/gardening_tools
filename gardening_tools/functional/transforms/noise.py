import torch
import numpy as np


def numpy_additive_noise(image, mean, sigma, clip_to_input_range: bool = False):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()
    image += np.random.normal(mean, sigma, image.shape)
    if clip_to_input_range:
        image = np.clip(image, a_min=img_min, a_max=img_max)
    return image


def numpy_multiplicative_noise(image, mean, sigma, clip_to_input_range: bool = False):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()
    gauss = np.random.normal(mean, sigma, image.shape)
    image += image * gauss
    if clip_to_input_range:
        image = np.clip(image, a_min=img_min, a_max=img_max)
    return image


def torch_additive_noise(image, mean, sigma, clip_to_input_range: bool = False):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()
    noise = torch.randn_like(image).mul_(sigma).add_(mean)
    image = image + noise
    if clip_to_input_range:
        image = torch.clamp(image, min=img_min, max=img_max)
    return image


def torch_multiplicative_noise(image, mean, sigma, clip_to_input_range: bool = False):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()
    gauss = torch.randn_like(image).mul_(sigma).add_(mean)
    image = image + image * gauss
    if clip_to_input_range:
        image = torch.clamp(image, min=img_min, max=img_max)
    return image


def torch_additive_noise_batched(
    images: torch.Tensor,
    means: torch.Tensor,
    sigmas: torch.Tensor,
    clip_to_input_range: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    if clip_to_input_range:
        reduce_dims = tuple(range(1, images.ndim))
        img_min = images.amin(dim=reduce_dims, keepdim=True)
        img_max = images.amax(dim=reduce_dims, keepdim=True)

    noise = torch.randn_like(images)
    noise.mul_(sigmas).add_(means)
    if inplace:
        images.add_(noise)
        if clip_to_input_range:
            images.clamp_(min=img_min, max=img_max)
        return images

    out = images + noise
    if clip_to_input_range:
        out = torch.clamp(out, min=img_min, max=img_max)
    return out


def torch_multiplicative_noise_batched(
    images: torch.Tensor,
    means: torch.Tensor,
    sigmas: torch.Tensor,
    clip_to_input_range: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    if clip_to_input_range:
        reduce_dims = tuple(range(1, images.ndim))
        img_min = images.amin(dim=reduce_dims, keepdim=True)
        img_max = images.amax(dim=reduce_dims, keepdim=True)

    gauss = torch.randn_like(images)
    gauss.mul_(sigmas).add_(means)
    if inplace:
        images.addcmul_(images, gauss)
        if clip_to_input_range:
            images.clamp_(min=img_min, max=img_max)
        return images

    out = images + images * gauss
    if clip_to_input_range:
        out = torch.clamp(out, min=img_min, max=img_max)
    return out

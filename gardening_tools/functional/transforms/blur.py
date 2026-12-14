import math

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from scipy.ndimage import gaussian_filter


def numpy_blur(image, sigma, clip_to_input_range):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()

    image = gaussian_filter(image, sigma, order=0)
    if clip_to_input_range:
        image = np.clip(image, a_min=img_min, a_max=img_max)

    return image


def torch_blur(
    image: torch.Tensor, sigma: float, clip_to_input_range: bool = True
) -> torch.Tensor:
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()

    if image.ndim == 2:
        image = blur_2D(image, sigma)
    elif image.ndim == 3:
        image = blur_3D(image, sigma)
    else:
        raise ValueError(f"Unsupported image shape for blur: {image.shape}")

    if clip_to_input_range:
        image = torch.clamp(image, min=img_min, max=img_max)
    return image


def blur_2D(image: torch.Tensor, sigma: float) -> torch.Tensor:
    assert image.ndim == 2, "Expected [H, W] tensor"

    image = image.unsqueeze(0).unsqueeze(0)
    image = TF.gaussian_blur(
        image, kernel_size=int(2 * round(3 * sigma) + 1), sigma=sigma
    )
    return image.squeeze(0).squeeze(0)


def blur_3D(image: torch.Tensor, sigma: float) -> torch.Tensor:
    assert image.ndim == 3, "Expected [D, H, W] tensor"

    kernel_size = int(2 * round(3 * sigma) + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    pad = kernel_size // 2
    if pad == 0:
        return image.clone()

    D, H, W = image.shape
    # Fast zero-copy separable 3D Gaussian blur without permutes, H2D syncs, or cuDNN 1-channel conv3d workspace:
    # - For typical kernels (kernel_size <= 15), use zero-copy conv1d (W) + depthwise conv2d (H) + symmetric shift-add (D)
    #   on CUDA (avoids cuDNN's 126 MB im2col workspace & slow C=1 conv3d fallback), and symmetric shift-add on CPU.
    # - For very large kernels (kernel_size > 15), use 3 separable F.conv3d calls with kernels created directly on device.
    if kernel_size <= 15:
        raw_w = [
            math.exp(-((i - pad) ** 2) / (2.0 * sigma * sigma))
            for i in range(kernel_size)
        ]
        w_sum = sum(raw_w)
        kw = [w / w_sum for w in raw_w]

        if image.device.type == "cuda":
            coords = torch.arange(kernel_size, device=image.device, dtype=torch.float32) - pad
            kernel = torch.exp(-(coords**2) / (2.0 * sigma**2))
            kernel = (kernel / kernel.sum()).to(dtype=image.dtype)

            # Axis 2 (W): zero-copy contiguous 1D conv
            v = F.conv1d(
                image.reshape(D * H, 1, W), kernel.view(1, 1, kernel_size), padding=pad
            ).view(D, H, W)
            # Axis 1 (H): zero-copy depthwise 2D conv (groups=D avoids im2col workspace)
            kh = kernel.view(1, 1, kernel_size, 1).expand(D, 1, kernel_size, 1)
            v = F.conv2d(v.unsqueeze(0), kh, padding=(pad, 0), groups=D).squeeze(0)
            # Axis 0 (D): symmetric shift-add along contiguous H*W slices
            out = v * kw[pad]
            for o in range(1, min(pad + 1, D)):
                w = kw[pad + o]
                out[o:].add_(v[:-o], alpha=w)
                out[:-o].add_(v[o:], alpha=w)
            return out
        else:
            out = image * kw[pad]
            for o in range(1, min(pad + 1, D)):
                w = kw[pad + o]
                out[o:].add_(image[:-o], alpha=w)
                out[:-o].add_(image[o:], alpha=w)
            out2 = out * kw[pad]
            for o in range(1, min(pad + 1, H)):
                w = kw[pad + o]
                out2[:, o:].add_(out[:, :-o], alpha=w)
                out2[:, :-o].add_(out[:, o:], alpha=w)
            del out
            out3 = out2 * kw[pad]
            for o in range(1, min(pad + 1, W)):
                w = kw[pad + o]
                out3[:, :, o:].add_(out2[:, :, :-o], alpha=w)
                out3[:, :, :-o].add_(out2[:, :, o:], alpha=w)
            return out3

    coords = torch.arange(kernel_size, device=image.device, dtype=torch.float32) - pad
    kernel = torch.exp(-(coords**2) / (2.0 * sigma**2))
    kernel = (kernel / kernel.sum()).to(dtype=image.dtype)

    volume = image.unsqueeze(0).unsqueeze(0)
    volume = F.conv3d(volume, kernel.view(1, 1, kernel_size, 1, 1), padding=(pad, 0, 0))
    volume = F.conv3d(volume, kernel.view(1, 1, 1, kernel_size, 1), padding=(0, pad, 0))
    volume = F.conv3d(volume, kernel.view(1, 1, 1, 1, kernel_size), padding=(0, 0, pad))
    return volume.squeeze(0).squeeze(0)


def torch_blur_grouped(
    images: torch.Tensor,
    sigmas: list[float],
    kernel_size: int,
    clip_to_input_range: bool = False,
) -> torch.Tensor:
    """
    Apply separable Gaussian blur with per-sample `sigmas` sharing `kernel_size` to a batch
    `images` of shape (K, H, W) or (K, D, H, W) using grouped conv2d/conv3d.
    """
    K = images.shape[0]
    ndim = images.ndim - 1
    pad = kernel_size // 2

    if clip_to_input_range:
        reduce_dims = tuple(range(1, images.ndim))
        img_min = images.amin(dim=reduce_dims, keepdim=True)
        img_max = images.amax(dim=reduce_dims, keepdim=True)

    if images.device.type == "cuda":
        sigmas_t = (
            torch.tensor(sigmas, dtype=torch.float32, pin_memory=True)
            .to(device=images.device, non_blocking=True)
            .unsqueeze(1)
        )
    else:
        sigmas_t = torch.tensor(sigmas, device=images.device, dtype=torch.float32).unsqueeze(1)
    coords = (torch.arange(kernel_size, device=images.device, dtype=torch.float32) - pad).unsqueeze(0)
    kernels = torch.exp(-(coords**2) / (2.0 * (sigmas_t**2)))
    kernels = (kernels / kernels.sum(dim=1, keepdim=True)).to(dtype=images.dtype)

    x = images.unsqueeze(0)  # (1, K, *spatial)
    if ndim == 2:
        H, W = images.shape[1], images.shape[2]
        if pad < H and pad < W:
            x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
            x = F.conv2d(x, kernels.view(K, 1, 1, kernel_size), groups=K)
            x = F.conv2d(x, kernels.view(K, 1, kernel_size, 1), groups=K)
        else:
            out = torch.empty_like(images)
            for i, s in enumerate(sigmas):
                out[i] = blur_2D(images[i], s)
            x = out.unsqueeze(0)
    elif ndim == 3:
        x = F.conv3d(x, kernels.view(K, 1, kernel_size, 1, 1), padding=(pad, 0, 0), groups=K)
        x = F.conv3d(x, kernels.view(K, 1, 1, kernel_size, 1), padding=(0, pad, 0), groups=K)
        x = F.conv3d(x, kernels.view(K, 1, 1, 1, kernel_size), padding=(0, 0, pad), groups=K)
    else:
        raise ValueError(f"Unsupported image shape for blur: {images.shape}")

    out = x.squeeze(0)
    if clip_to_input_range:
        out = torch.clamp(out, min=img_min, max=img_max)
    return out

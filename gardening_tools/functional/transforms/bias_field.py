import numpy as np
import torch


def numpy_bias_field(image, clip_to_input_range: bool = False):
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()

    if len(image.shape) == 3:
        x, y, z = image.shape
        x0 = np.random.randint(0, x)
        y0 = np.random.randint(0, y)
        z0 = np.random.randint(0, z)
        gx = ((np.arange(x, dtype=np.float64) - x0) ** 2) / (x**2)
        gy = ((np.arange(y, dtype=np.float64) - y0) ** 2) / (y**2)
        gz = ((np.arange(z, dtype=np.float64) - z0) ** 2) / (z**2)
        G = 1 - (gx[:, None, None] + gy[None, :, None] + gz[None, None, :])
    else:
        x, y = image.shape
        x0 = np.random.randint(0, x)
        y0 = np.random.randint(0, y)
        gx = ((np.arange(x, dtype=np.float64) - x0) ** 2) / (x**2)
        gy = ((np.arange(y, dtype=np.float64) - y0) ** 2) / (y**2)
        G = 1 - (gx[:, None] + gy[None, :])
    image = np.multiply(G, image)
    if clip_to_input_range:
        image = np.clip(image, a_min=img_min, a_max=img_max)
    return image


def torch_bias_field(
    image: torch.Tensor, clip_to_input_range: bool = False
) -> torch.Tensor:
    device = image.device
    dtype = image.dtype
    if clip_to_input_range:
        img_min = image.min()
        img_max = image.max()

    if image.ndim == 3:
        x, y, z = image.shape
        x0 = torch.randint(0, x, (1,), device=device)
        y0 = torch.randint(0, y, (1,), device=device)
        z0 = torch.randint(0, z, (1,), device=device)
        gx = (((torch.arange(x, device=device, dtype=torch.float32) - x0) ** 2) / (x**2)).to(dtype)
        gy = (((torch.arange(y, device=device, dtype=torch.float32) - y0) ** 2) / (y**2)).to(dtype)
        gz = (((torch.arange(z, device=device, dtype=torch.float32) - z0) ** 2) / (z**2)).to(dtype)
        G = (gx[:, None, None] + gy[None, :, None]) + gz[None, None, :]
        G.neg_().add_(1.0)
    else:
        assert image.ndim == 2, "Expected [H, W] tensor"
        x, y = image.shape
        x0 = torch.randint(0, x, (1,), device=device)
        y0 = torch.randint(0, y, (1,), device=device)
        gx = (((torch.arange(x, device=device, dtype=torch.float32) - x0) ** 2) / (x**2)).to(dtype)
        gy = (((torch.arange(y, device=device, dtype=torch.float32) - y0) ** 2) / (y**2)).to(dtype)
        G = 1.0 - (gx[:, None] + gy[None, :])

    image = G * image

    if clip_to_input_range:
        image = torch.clamp(image, min=img_min, max=img_max)

    return image


def torch_bias_field_batched(
    images: torch.Tensor,
    clip_to_input_range: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """
    Apply independent random quadratic bias fields to a batch of 2D `(K, H, W)` or 3D `(K, D, H, W)` images.
    """
    device = images.device
    dtype = images.dtype
    K = images.shape[0]
    ndim = images.ndim - 1

    if clip_to_input_range:
        reduce_dims = tuple(range(1, images.ndim))
        img_min = images.amin(dim=reduce_dims, keepdim=True)
        img_max = images.amax(dim=reduce_dims, keepdim=True)

    if ndim == 3:
        x, y, z = images.shape[1], images.shape[2], images.shape[3]
        x0 = torch.randint(0, x, (K, 1), device=device)
        y0 = torch.randint(0, y, (K, 1), device=device)
        z0 = torch.randint(0, z, (K, 1), device=device)
        gx = (((torch.arange(x, device=device, dtype=torch.float32).unsqueeze(0) - x0) ** 2) / (x**2)).to(dtype)
        gy = (((torch.arange(y, device=device, dtype=torch.float32).unsqueeze(0) - y0) ** 2) / (y**2)).to(dtype)
        gz = (((torch.arange(z, device=device, dtype=torch.float32).unsqueeze(0) - z0) ** 2) / (z**2)).to(dtype)
        G = (gx[:, :, None, None] + gy[:, None, :, None]) + gz[:, None, None, :]
        G.neg_().add_(1.0)
    elif ndim == 2:
        x, y = images.shape[1], images.shape[2]
        x0 = torch.randint(0, x, (K, 1), device=device)
        y0 = torch.randint(0, y, (K, 1), device=device)
        gx = (((torch.arange(x, device=device, dtype=torch.float32).unsqueeze(0) - x0) ** 2) / (x**2)).to(dtype)
        gy = (((torch.arange(y, device=device, dtype=torch.float32).unsqueeze(0) - y0) ** 2) / (y**2)).to(dtype)
        G = gx[:, :, None] + gy[:, None, :]
        G.neg_().add_(1.0)
    else:
        raise ValueError(f"Expected (K, H, W) or (K, D, H, W) tensor, got {images.shape}")

    if inplace:
        images.mul_(G)
        if clip_to_input_range:
            images.clamp_(min=img_min, max=img_max)
        return images

    out = images * G
    if clip_to_input_range:
        out = torch.clamp(out, min=img_min, max=img_max)
    return out

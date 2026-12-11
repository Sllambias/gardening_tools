import math
import torch


def _normalize_token_size(spatial_shape: tuple[int, ...], token_size) -> tuple[int, ...]:
    if len(token_size) == 1:
        ts = tuple(token_size) * len(spatial_shape)
    else:
        ts = tuple(token_size)
    assert len(spatial_shape) == len(ts), (
        f"mask token size not compatible with input data — token: {list(ts)}, image shape: {spatial_shape}"
    )
    return ts


def _generate_masked_out_flags(
    num_masks: int,
    spatial_shape: tuple[int, ...],
    ratio: float,
    token_size,
    device: torch.device,
) -> torch.Tensor:
    """
    Generate `num_masks` independent boolean tensors of shape `(num_masks, *spatial_shape)`
    where True indicates a MASKED (zeroed/replaced) position and False indicates a KEPT position.
    Runs completely on `device` with zero CUDA-CPU syncs or H2D transfers.
    """
    ts = _normalize_token_size(spatial_shape, token_size)
    grid_dims = tuple(math.ceil(s / t) for s, t in zip(spatial_shape, ts))
    grid_size = math.prod(grid_dims)
    num_masked = int(grid_size * ratio)

    if num_masked <= 0:
        return torch.zeros((num_masks, *spatial_shape), dtype=torch.bool, device=device)
    if num_masked >= grid_size:
        return torch.ones((num_masks, *spatial_shape), dtype=torch.bool, device=device)

    noise = torch.rand((num_masks, grid_size), device=device)
    order = torch.argsort(noise, dim=1)
    if num_masked <= grid_size // 2:
        grid_flat = torch.zeros((num_masks, grid_size), dtype=torch.bool, device=device)
        grid_flat.scatter_(1, order[:, :num_masked], True)
    else:
        grid_flat = torch.ones((num_masks, grid_size), dtype=torch.bool, device=device)
        grid_flat.scatter_(1, order[:, num_masked:], False)

    # Upsample from (num_masks, *grid_dims) to (num_masks, *upsampled_shape) in one reshape
    unsq_shape = [num_masks]
    exp_shape = [num_masks]
    up_shape = [num_masks]
    for g, t in zip(grid_dims, ts):
        unsq_shape.extend((g, 1))
        exp_shape.extend((g, t))
        up_shape.append(g * t)

    grid = grid_flat.view(*unsq_shape).expand(*exp_shape).reshape(*up_shape)
    if tuple(up_shape[1:]) != tuple(spatial_shape):
        slices = (slice(None),) + tuple(slice(0, s) for s in spatial_shape)
        grid = grid[slices].contiguous()
    return grid


def torch_mask(
    image: torch.Tensor, pixel_value: float, ratio: float, token_size: list[int]
) -> torch.Tensor:
    """
    We need to mask image over all channels thus input should be 3d tensor of shape (x, y, z) or 2d tensor of shape (x, y)
    """
    masked_out = _generate_masked_out_flags(
        1, tuple(image.shape), ratio, token_size, image.device
    )[0]
    image.masked_fill_(masked_out, pixel_value)
    mask = masked_out.logical_not_().to(dtype=image.dtype)
    return image, mask


def torch_mask_from_mask(
    image: torch.Tensor, mask: torch.Tensor, pixel_value: float
) -> torch.Tensor:
    masked_out = ~mask if mask.dtype == torch.bool else (mask == 0)
    image.masked_fill_(masked_out, pixel_value)
    return image


def torch_mask_all_channels(
    image: torch.Tensor,
    pixel_value: float,
    ratio: float,
    token_size: list[int],
    reuse_mask: bool = False,
) -> torch.Tensor:
    """
    Expects (c,x,y,z) or (c,x,y) as input.
    """
    num_channels = image.shape[0]
    spatial_shape = tuple(image.shape[1:])

    if reuse_mask or num_channels == 1:
        masked_out = _generate_masked_out_flags(
            1, spatial_shape, ratio, token_size, image.device
        )[0]
        image.masked_fill_(masked_out, pixel_value)
        mask = masked_out.logical_not_().to(dtype=image.dtype)
        return image, mask

    masked_out = _generate_masked_out_flags(
        num_channels, spatial_shape, ratio, token_size, image.device
    )
    image.masked_fill_(masked_out, pixel_value)
    mask = (~masked_out[0]).to(dtype=image.dtype)
    return image, mask


def torch_mask_batched(
    image: torch.Tensor,
    pixel_value: float,
    ratio: float,
    token_size: list[int],
    reuse_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Batched masking for inputs of shape (B, C, *spatial).
    Returns (masked_image, keep_mask_bool) where keep_mask_bool has shape (B, C, *spatial) and dtype torch.bool.
    """
    B, C = image.shape[0], image.shape[1]
    spatial_shape = tuple(image.shape[2:])

    if reuse_mask or C == 1:
        masked_out = _generate_masked_out_flags(
            B, spatial_shape, ratio, token_size, image.device
        ).unsqueeze(1)
        image.masked_fill_(masked_out, pixel_value)
        keep_mask = masked_out.logical_not_()
        if C > 1:
            keep_mask = keep_mask.expand(B, C, *spatial_shape).contiguous()
        return image, keep_mask

    masked_out = _generate_masked_out_flags(
        B * C, spatial_shape, ratio, token_size, image.device
    ).view(B, C, *spatial_shape)
    image.masked_fill_(masked_out, pixel_value)
    keep_mask = masked_out.logical_not_()
    return image, keep_mask

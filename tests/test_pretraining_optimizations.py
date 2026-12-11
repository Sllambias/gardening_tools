"""Unit tests verifying numerical/statistical equivalence, dtype/device/shape contracts,
zero CUDA-CPU syncs, and torch.compile compatibility for gardening_tools optimizations.
"""

import contextlib
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from gardening_tools.functional.transforms.bias_field import torch_bias_field
from gardening_tools.functional.transforms.blur import blur_3D, torch_blur
from gardening_tools.functional.transforms.gamma import torch_gamma
from gardening_tools.functional.transforms.masking import (
    torch_mask,
    torch_mask_all_channels,
    torch_mask_batched,
    torch_mask_from_mask,
)
from gardening_tools.functional.transforms.motion_ghosting import torch_motion_ghosting
from gardening_tools.functional.transforms.noise import (
    torch_additive_noise,
    torch_multiplicative_noise,
)
from gardening_tools.functional.transforms.ringing import torch_gibbs_ringing
from gardening_tools.functional.transforms.sampling import torch_resize, torch_simulate_lowres
from gardening_tools.functional.transforms.spatial import (
    Rx,
    Ry,
    Rz,
    Rz2D,
    torch_create_zero_centered_coordinate_matrix,
    torch_spatial,
)
from gardening_tools.modules.networks.components.eva import Eva
from gardening_tools.modules.networks.primus import Primus
from gardening_tools.modules.transforms.bias_field import Torch_BiasField
from gardening_tools.modules.transforms.blur import Torch_Blur
from gardening_tools.modules.transforms.gamma import Torch_Gamma
from gardening_tools.modules.transforms.masking import Torch_Mask
from gardening_tools.modules.transforms.motion_ghosting import Torch_MotionGhosting
from gardening_tools.modules.transforms.noise import (
    Torch_AdditiveNoise,
    Torch_MultiplicativeNoise,
)
from gardening_tools.modules.transforms.ringing import Torch_GibbsRinging
from gardening_tools.modules.transforms.sampling import Torch_SimulateLowres

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES = [torch.float32, torch.bfloat16]


@contextlib.contextmanager
def assert_no_cuda_sync():
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Reference (pre-optimization) implementations for exact equivalence checks
# ---------------------------------------------------------------------------


def _ref_blur_3D(image: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel_size = int(2 * round(3 * sigma) + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1
    coords = torch.arange(kernel_size) - kernel_size // 2
    kernel = torch.exp(-(coords.float() ** 2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, -1)
    volume = image
    for axis in range(3):
        permute_order = list(range(3))
        permute_order[axis], permute_order[-1] = permute_order[-1], permute_order[axis]
        volume = volume.permute(permute_order).contiguous()
        shape = volume.shape
        volume = volume.view(-1, 1, shape[-1])
        volume = F.conv1d(volume, kernel.to(volume.device), padding=kernel.shape[-1] // 2)
        volume = volume.view(shape)
        volume = volume.permute(permute_order).contiguous()
    return volume


def _ref_torch_gibbs_ringing(image, num_sample, mode="rect", axes=None, clip_to_input_range=False):
    img_min = image.min()
    img_max = image.max()
    offset = -img_min if img_min < 0 else 0
    image = image + offset
    kspace = torch.fft.fftshift(
        torch.fft.fftn(image, dim=list(range(image.ndim))), dim=list(range(image.ndim))
    )
    shape = image.shape
    center = [s // 2 for s in shape]
    if mode == "rect":
        mask = torch.ones_like(kspace, dtype=torch.bool)
        for axis in axes:
            c = center[axis]
            half = num_sample // 2
            slc = [slice(None)] * image.ndim
            for i in range(shape[axis]):
                if not (c - half <= i < c + half):
                    slc[axis] = slice(i, i + 1)
                    mask[tuple(slc)] = False
        kspace[~mask] = 0
    else:
        coords = torch.meshgrid(
            [torch.arange(s, device=image.device) - c for s, c in zip(shape, center)],
            indexing="ij",
        )
        dist = torch.sqrt(sum((g.float() ** 2 for g in coords)))
        mask = dist <= num_sample
        kspace[~mask] = 0
    result = torch.fft.ifftn(
        torch.fft.ifftshift(kspace, dim=list(range(image.ndim))),
        dim=list(range(image.ndim)),
    ).abs()
    result = result - offset
    if clip_to_input_range:
        result = torch.clamp(result, min=img_min, max=img_max)
    return result


def _ref_torch_motion_ghosting(image, alpha, num_reps, axis, clip_to_input_range=False):
    img_min = image.min()
    img_max = image.max()
    m = min(0, img_min.item())
    image = image + abs(m)
    if image.ndim == 3:
        image = torch.fft.fftn(image, dim=[0, 1, 2])
        if axis == 0:
            image[0:-1:num_reps, :, :] = alpha * image[0:-1:num_reps, :, :]
        elif axis == 1:
            image[:, 0:-1:num_reps, :] = alpha * image[:, 0:-1:num_reps, :]
        else:
            image[:, :, 0:-1:num_reps] = alpha * image[:, :, 0:-1:num_reps]
        image = torch.abs(torch.fft.ifftn(image, dim=[0, 1, 2]))
    else:
        image = torch.fft.fftn(image, dim=[0, 1])
        if axis == 0:
            image[0:-1:num_reps, :] = alpha * image[0:-1:num_reps, :]
        else:
            image[:, 0:-1:num_reps] = alpha * image[:, 0:-1:num_reps]
        image = torch.abs(torch.fft.ifftn(image, dim=[0, 1]))
    image = image - abs(m)
    if clip_to_input_range:
        image = torch.clamp(image, min=img_min, max=img_max)
    return image


def _ref_torch_simulate_lowres(image, target_shape, clip_to_input_range):
    original_shape = image.shape
    img_min = image.min()
    img_max = image.max()
    image = image.float()
    if image.ndim == 2:
        image = image.unsqueeze(0).unsqueeze(0)
        mode_down, mode_up = "nearest-exact", "bicubic"
    else:
        image = image.unsqueeze(0).unsqueeze(0)
        mode_down, mode_up = "nearest-exact", "trilinear"
    down = F.interpolate(image, size=tuple(target_shape), mode=mode_down)
    up = F.interpolate(down, size=tuple(original_shape), mode=mode_up, align_corners=False)
    result = up.squeeze(0).squeeze(0)
    if clip_to_input_range:
        result = result.clamp(min=img_min.item(), max=img_max.item())
    return result


def _ref_torch_spatial_affine(
    image,
    patch_size,
    p_rot,
    p_rot_per_axis,
    p_scale,
    x_rot,
    y_rot,
    z_rot,
    scale_factor,
    clip_to_input_range,
    label=None,
    do_crop=True,
    random_crop=True,
    seed=42,
):
    torch.manual_seed(seed)
    device, dtype, orig_ndim = image.device, image.dtype, image.ndim
    ndim = len(patch_size)

    def _prepare(x):
        return x[None, None] if orig_ndim == ndim else x[None] if orig_ndim == ndim + 1 else x

    def _restore(x, target_ndim):
        if x is None:
            return None
        for _ in range(x.ndim - target_ndim):
            x = x.squeeze(0)
        return x

    image = _prepare(image)
    if label is not None:
        label = _prepare(label)
    if not do_crop:
        patch_size = image.shape[2:]

    _ = torch.rand(1).item() < 0.0  # apply_deform
    apply_rot = torch.rand(1).item() < p_rot
    apply_scale = torch.rand(1).item() < p_scale

    coords = torch_create_zero_centered_coordinate_matrix(patch_size).to(device, dtype)
    if apply_rot:
        rot = torch.eye(ndim, device=device, dtype=dtype)
        if ndim == 2:
            rot = rot @ torch.from_numpy(Rz2D(z_rot)).to(device=device, dtype=dtype)
        else:
            if torch.rand(1) < p_rot_per_axis:
                rot = rot @ torch.from_numpy(Rx(x_rot)).to(device=device, dtype=dtype)
            if torch.rand(1) < p_rot_per_axis:
                rot = rot @ torch.from_numpy(Ry(y_rot)).to(device=device, dtype=dtype)
            if torch.rand(1) < p_rot_per_axis:
                rot = rot @ torch.from_numpy(Rz(z_rot)).to(device=device, dtype=dtype)
        coords = (rot @ coords.view(ndim, -1)).view_as(coords)
    if apply_scale:
        coords *= scale_factor
    if random_crop and do_crop:
        for d in range(ndim):
            lo = patch_size[d] // 2
            hi = image.shape[d + 2] - patch_size[d] // 2 + 1
            coords[d] += torch.randint(lo, hi, (1,), device=device)
    else:
        for d in range(ndim):
            coords[d] += image.shape[d + 2] / 2 - 0.5
    for d in range(ndim):
        coords[d] = 2 * coords[d] / (image.shape[d + 2] - 1) - 1
    grid = coords.permute(*range(1, ndim + 1), 0)
    grid = torch.stack([grid] * image.shape[0], dim=0)
    grid = grid[..., [1, 0]] if ndim == 2 else grid[..., [2, 1, 0]]
    image_canvas = F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    if clip_to_input_range:
        image_canvas = torch.clamp(image_canvas, min=image.min(), max=image.max())
    label_canvas = None
    if label is not None:
        label_canvas = F.grid_sample(
            label.float(), grid, mode="nearest", padding_mode="zeros", align_corners=True
        ).to(label.dtype)
    return _restore(image_canvas, orig_ndim), _restore(label_canvas, orig_ndim) if label_canvas is not None else None


def _ref_restore_full_sequence(mask_token, x, keep_indices, num_patches):
    B, num_kept, C = x.shape
    device = x.device
    num_masked = num_patches - num_kept
    mask_tokens = mask_token.repeat(B, num_masked, 1)
    restored = torch.zeros(B, num_patches, C, device=device)
    restored_mask = torch.zeros(B, num_patches, dtype=torch.bool, device=device)
    for i in range(B):
        kept_pos = keep_indices[i]
        all_indices = torch.arange(num_patches, device=device)
        mask = torch.ones(num_patches, device=device, dtype=torch.bool)
        mask[kept_pos] = False
        masked_pos = all_indices[mask]
        restored[i, kept_pos] = x[i]
        restored[i, masked_pos] = mask_tokens[i, : len(masked_pos)]
        restored_mask[i, kept_pos] = True
    return restored, restored_mask


# ---------------------------------------------------------------------------
# 1. Masking tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial_shape", [(16, 16), (15, 19), (16, 16, 16), (13, 15, 17)])
@pytest.mark.parametrize("ratio", [0.0, 0.6, 1.0])
def test_torch_mask_correctness(device, dtype, spatial_shape, ratio):
    token_size = [4]
    orig_img = torch.randn(spatial_shape, device=device, dtype=dtype) + 5.0
    img = orig_img.clone()

    out_img, mask = torch_mask(img, pixel_value=-1.0, ratio=ratio, token_size=token_size)
    # Caller's token_size must NOT be mutated
    assert token_size == [4]
    assert out_img.shape == spatial_shape
    assert out_img.dtype == dtype
    assert mask.shape == spatial_shape
    assert mask.dtype == dtype

    keep = mask == 1
    masked = mask == 0
    assert (keep | masked).all()
    if masked.any():
        assert torch.all(out_img[masked] == -1.0)
    if keep.any():
        assert torch.equal(out_img[keep], orig_img[keep])

    # Check exact token count for divisible shapes
    if all(s % 4 == 0 for s in spatial_shape):
        grid_size = math.prod(s // 4 for s in spatial_shape)
        expected_masked_voxels = int(grid_size * ratio) * (4 ** len(spatial_shape))
        assert int(masked.sum().item()) == expected_masked_voxels


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reuse_mask", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_torch_mask_all_channels_and_module(device, dtype, reuse_mask, batched):
    if batched:
        x = torch.randn((4, 3, 16, 16, 16), device=device, dtype=dtype) + 3.0
        orig = x.clone()
        out, mask = torch_mask_batched(x, pixel_value=0.0, ratio=0.6, token_size=[4], reuse_mask=reuse_mask)
        assert out.shape == orig.shape and out.dtype == dtype
        assert mask.shape == orig.shape and mask.dtype == torch.bool
        assert torch.all(out[~mask] == 0.0)
        assert torch.equal(out[mask], orig[mask])
        if reuse_mask:
            assert torch.equal(mask[:, 0], mask[:, 1])
            assert torch.equal(mask[:, 0], mask[:, 2])
        else:
            # Independent across channels (with 64 tokens, collision probability is negligible)
            assert not torch.equal(mask[:, 0], mask[:, 1])

        # Module test (2D then 3D with default token_size to verify no mutable-default bug!)
        tform = Torch_Mask(ratio=0.6, batched=True)
        d3 = tform({"image": orig.clone()})
        assert d3["mask"].shape == orig.shape and d3["mask"].dtype == torch.bool
        d2 = tform({"image": torch.randn((4, 1, 16, 16), device=device, dtype=dtype)})
        assert d2["mask"].shape == (4, 1, 16, 16) and d2["mask"].dtype == torch.bool
    else:
        x = torch.randn((3, 16, 16), device=device, dtype=dtype) + 3.0
        orig = x.clone()
        out, mask = torch_mask_all_channels(x, pixel_value=0.0, ratio=0.6, token_size=[4], reuse_mask=reuse_mask)
        assert out.shape == orig.shape and out.dtype == dtype
        assert mask.shape == (16, 16)
        keep0 = mask == 1
        assert torch.all(out[0][~keep0] == 0.0)
        assert torch.equal(out[0][keep0], orig[0][keep0])
        if reuse_mask:
            for c in range(3):
                assert torch.all(out[c][~keep0] == 0.0)
                assert torch.equal(out[c][keep0], orig[c][keep0])

        tform = Torch_Mask(ratio=0.6, batched=False)
        d = tform({"image": orig.clone()})
        assert d["image"].shape == orig.shape
        assert d["mask"].shape == (16, 16)

    # torch_mask_from_mask with bool and float masks
    y = torch.ones((16, 16), device=device, dtype=dtype) * 5.0
    m_bool = torch.zeros((16, 16), device=device, dtype=torch.bool)
    m_bool[:8, :] = True
    y_out = torch_mask_from_mask(y.clone(), m_bool, pixel_value=-2.0)
    assert torch.all(y_out[:8, :] == 5.0) and torch.all(y_out[8:, :] == -2.0)
    y_out2 = torch_mask_from_mask(y.clone(), m_bool.to(dtype), pixel_value=-2.0)
    assert torch.equal(y_out, y_out2)


# ---------------------------------------------------------------------------
# 2. Gibbs ringing tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,axes", [((32, 32), [0]), ((32, 32), [0, 1]), ((24, 24, 24), [1]), ((24, 24, 24), [0, 2])])
@pytest.mark.parametrize("mode", ["rect", "radial"])
@pytest.mark.parametrize("clip", [False, True])
def test_torch_gibbs_ringing_equivalence(device, shape, axes, mode, clip):
    torch.manual_seed(0)
    # Include negative values to test offset path
    x = torch.randn(shape, device=device, dtype=torch.float32) * 2.0 - 0.5
    ref = _ref_torch_gibbs_ringing(x.clone(), num_sample=14, mode=mode, axes=axes, clip_to_input_range=clip)
    opt = torch_gibbs_ringing(x.clone(), num_sample=14, mode=mode, axes=axes, clip_to_input_range=clip)
    assert torch.allclose(opt, ref, atol=1e-5, rtol=1e-5)

    # Positive-only input (offset = 0)
    x_pos = x.abs() + 1.0
    ref_p = _ref_torch_gibbs_ringing(x_pos.clone(), num_sample=14, mode=mode, axes=axes, clip_to_input_range=clip)
    opt_p = torch_gibbs_ringing(x_pos.clone(), num_sample=14, mode=mode, axes=axes, clip_to_input_range=clip)
    assert torch.allclose(opt_p, ref_p, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_gibbs_ringing_module_and_bf16(device, dtype):
    x = torch.randn((4, 2, 24, 24), device=device, dtype=dtype)
    tform = Torch_GibbsRinging(p_per_channel=1.0, cut_freq=(10, 16), axes=(0, 2), clip_to_input_range=True, batched=True)
    out = tform({"image": x.clone()})["image"]
    assert out.shape == x.shape and out.dtype == dtype

    # Edge case: num_sample = 0
    z = torch_gibbs_ringing(x[0, 0].clone(), num_sample=0, mode="rect", axes=[0])
    assert z.shape == x[0, 0].shape and z.dtype == dtype


# ---------------------------------------------------------------------------
# 3. Motion ghosting & Simulate lowres tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,axis", [((32, 32), 0), ((32, 32), 1), ((24, 24, 24), 0), ((24, 24, 24), 1), ((24, 24, 24), 2)])
@pytest.mark.parametrize("clip", [False, True])
def test_torch_motion_ghosting_equivalence(device, shape, axis, clip):
    torch.manual_seed(1)
    x = torch.randn(shape, device=device, dtype=torch.float32) * 3.0 - 1.0
    ref = _ref_torch_motion_ghosting(x.clone(), alpha=0.88, num_reps=3, axis=axis, clip_to_input_range=clip)
    opt = torch_motion_ghosting(x.clone(), alpha=0.88, num_reps=3, axis=axis, clip_to_input_range=clip)
    assert torch.allclose(opt, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,target_shape", [((32, 32), (20, 32)), ((24, 24, 24), (14, 24, 18))])
@pytest.mark.parametrize("clip", [False, True])
def test_torch_simulate_lowres_equivalence(device, shape, target_shape, clip):
    torch.manual_seed(2)
    x = torch.randn(shape, device=device, dtype=torch.float32)
    ref = _ref_torch_simulate_lowres(x.clone(), target_shape=target_shape, clip_to_input_range=clip)
    opt = torch_simulate_lowres(x.clone(), target_shape=target_shape, clip_to_input_range=clip)
    assert torch.allclose(opt, ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_motion_ghosting_and_lowres_bf16_and_batched(device, dtype):
    x3 = torch.randn((4, 1, 24, 24, 24), device=device, dtype=dtype)
    out_mg = Torch_MotionGhosting(p_per_channel=1.0, axes=(0, 3), clip_to_input_range=True, batched=True)({"image": x3.clone()})["image"]
    assert out_mg.shape == x3.shape and out_mg.dtype == dtype

    out_lr = Torch_SimulateLowres(p_per_channel=1.0, p_per_axis=1.0, clip_to_input_range=True, batched=True)({"image": x3.clone()})["image"]
    assert out_lr.shape == x3.shape and out_lr.dtype == dtype

    resized = torch_resize(x3[0], target_size=(16, 16, 16), clip_to_input_range=True)
    assert resized.shape == (1, 16, 16, 16)


# ---------------------------------------------------------------------------
# 4. Blur 3D & batched intensity transforms tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sigma", [0.5, 0.85, 1.2])
@pytest.mark.parametrize("clip", [False, True])
def test_blur_3D_equivalence(device, sigma, clip):
    torch.manual_seed(3)
    x = torch.randn((24, 28, 20), device=device, dtype=torch.float32)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    try:
        # With TF32 disabled, separable conv3d matches conv1d bit-for-bit / 1e-5
        torch.backends.cudnn.allow_tf32 = False
        ref = _ref_blur_3D(x.clone(), sigma)
        opt = blur_3D(x.clone(), sigma)
        assert torch.allclose(opt, ref, atol=1e-5, rtol=1e-5)

        out = torch_blur(x.clone(), sigma, clip_to_input_range=clip)
        expected = torch.clamp(ref, min=x.min(), max=x.max()) if clip else ref
        assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32

    if device == "cuda":
        # With default TF32 enabled, still closely matches within TF32 tolerance
        opt_tf32 = blur_3D(x.clone(), sigma)
        assert torch.allclose(opt_tf32, ref, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 2, 24, 24), (3, 2, 16, 16, 16)])
@pytest.mark.parametrize("clip", [False, True])
def test_batched_intensity_transforms_contracts(device, dtype, shape, clip):
    x = torch.randn(shape, device=device, dtype=dtype)
    for tform in [
        Torch_AdditiveNoise(p_per_channel=1.0, clip_to_input_range=clip, batched=True),
        Torch_MultiplicativeNoise(p_per_channel=1.0, clip_to_input_range=clip, batched=True),
        Torch_BiasField(p_per_channel=1.0, clip_to_input_range=clip, batched=True),
        Torch_Gamma(p_all_channel=1.0, per_channel=True, clip_to_input_range=clip, batched=True),
        Torch_Gamma(p_all_channel=1.0, per_channel=False, clip_to_input_range=clip, batched=True),
        Torch_Blur(p_per_channel=1.0, clip_to_input_range=clip, batched=True),
    ]:
        inp = x.clone()
        out = tform({"image": inp})["image"]
        assert out.shape == shape
        assert out.dtype == dtype
        assert out.device == x.device
        assert torch.isfinite(out).all()
        # Gamma with per_channel=False clips to the whole sample's range, not each channel's.
        clips_per_sample = isinstance(tform, Torch_Gamma) and not tform.per_channel
        if clip and not clips_per_sample:
            dims = tuple(range(2, x.ndim))
            assert (out >= x.amin(dim=dims, keepdim=True) - 1e-2).all()
            assert (out <= x.amax(dim=dims, keepdim=True) + 1e-2).all()

    # Non-contiguous input check
    nc = x.transpose(-1, -2)
    assert not nc.is_contiguous()
    out_nc = Torch_BiasField(p_per_channel=1.0, clip_to_input_range=clip, batched=True)({"image": nc.clone()})["image"]
    assert out_nc.shape == nc.shape and out_nc.dtype == dtype


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(4, 2, 24, 24), (3, 2, 16, 16, 16)])
@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("batched", [True, False])
def test_gamma_inversion_is_undone(device, shape, per_channel, batched):
    # With gamma fixed at 1 the transform is the identity, inverted or not.
    x = torch.rand(shape, device=device) + 1.0
    tform = Torch_Gamma(
        p_all_channel=1.0,
        p_invert_image=1.0,
        gamma_range=(1.0, 1.0),
        per_channel=per_channel,
        batched=batched,
    )
    out = tform({"image": x.clone()})["image"]
    assert torch.allclose(out, x, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spatial", [(24, 28), (12, 14, 16)])
@pytest.mark.parametrize("clip", [False, True])
def test_batched_vs_per_sample_numerical_equivalence(device, spatial, clip, monkeypatch):
    """Replay identical random draws through batched and per-sample paths to verify numerical equivalence."""
    from gardening_tools.functional.transforms.bias_field import (
        torch_bias_field,
        torch_bias_field_batched,
    )
    from gardening_tools.functional.transforms.blur import (
        torch_blur,
        torch_blur_grouped,
    )
    from gardening_tools.functional.transforms.gamma import (
        torch_gamma,
        torch_gamma_batched,
    )
    from gardening_tools.functional.transforms.noise import (
        torch_additive_noise,
        torch_additive_noise_batched,
        torch_multiplicative_noise,
        torch_multiplicative_noise_batched,
    )
    from gardening_tools.modules.transforms.motion_ghosting import (
        _torch_motion_ghosting_batched,
    )
    from gardening_tools.modules.transforms.ringing import (
        _torch_gibbs_ringing_batched_axis,
    )

    torch.manual_seed(123)
    K, C = 4, 2
    ndim = len(spatial)
    x_4d = torch.randn((K, *spatial), device=device, dtype=torch.float32)
    x_5d = torch.randn((K, C, *spatial), device=device, dtype=torch.float32)

    # 1. Gamma (deterministic gamma > 1 and gamma < 1 via fixed draws, mixed invert_mask)
    import gardening_tools.functional.transforms.gamma as gamma_mod

    invert_mask = [True, False, True, False]
    for per_channel in (True, False):
        for g in (0.7, 1.65):
            # When lo < 1.0, gamma splits around 1.0 randomly; fix the sampled gamma tensor/scalar
            # so both batched and per-sample paths receive the exact same gamma value.
            monkeypatch.setattr(
                gamma_mod,
                "_sample_gamma_values",
                lambda gr, shape, dev, dt, _g=g: torch.full(shape, _g, device=dev, dtype=dt),
            )
            monkeypatch.setattr(np.random, "uniform", lambda a=0.0, b=1.0, _g=g: _g)
            for inplace in (False, True):
                out_b = torch_gamma_batched(
                    x_5d.clone(),
                    gamma_range=(g, g),
                    invert_mask=invert_mask,
                    per_channel=per_channel,
                    clip_to_input_range=clip,
                    inplace=inplace,
                )
                ref = torch.stack(
                    [
                        torch_gamma(
                            x_5d[i].clone(),
                            gamma_range=(g, g),
                            invert_image=invert_mask[i],
                            per_channel=per_channel,
                            clip_to_input_range=clip,
                        )
                        for i in range(K)
                    ],
                    dim=0,
                )
                assert torch.allclose(out_b, ref, atol=1e-6, rtol=1e-6)
        monkeypatch.undo()

    # 2. Blur (all sigmas share kernel_size=5 since round(3*s) == 2)
    sigmas = [0.60, 0.65, 0.72, 0.80]
    ksize = int(2 * round(3 * sigmas[0]) + 1)
    assert all(int(2 * round(3 * s) + 1) == ksize for s in sigmas)
    out_blur = torch_blur_grouped(x_4d.clone(), sigmas, kernel_size=ksize, clip_to_input_range=clip)
    ref_blur = torch.stack(
        [torch_blur(x_4d[i].clone(), sigmas[i], clip_to_input_range=clip) for i in range(K)],
        dim=0,
    )
    assert torch.allclose(out_blur, ref_blur, atol=1e-5, rtol=1e-5)

    # 3. Bias field (replay exact random centers)
    centers = [
        [int((i * 3 + d * 5) % spatial[d]) for i in range(K)]
        for d in range(ndim)
    ]
    batched_iter = iter(
        [torch.tensor(c, device=device, dtype=torch.long).unsqueeze(1) for c in centers]
    )
    monkeypatch.setattr(torch, "randint", lambda lo, hi, size, device=None: next(batched_iter))
    out_bf = torch_bias_field_batched(x_4d.clone(), clip_to_input_range=clip, inplace=False)
    batched_iter2 = iter(
        [torch.tensor(c, device=device, dtype=torch.long).unsqueeze(1) for c in centers]
    )
    monkeypatch.setattr(torch, "randint", lambda lo, hi, size, device=None: next(batched_iter2))
    out_bf_ip = torch_bias_field_batched(x_4d.clone(), clip_to_input_range=clip, inplace=True)

    ref_bf_list = []
    for i in range(K):
        sample_iter = iter(
            [torch.tensor([centers[d][i]], device=device, dtype=torch.long) for d in range(ndim)]
        )
        monkeypatch.setattr(torch, "randint", lambda lo, hi, size, device=None: next(sample_iter))
        ref_bf_list.append(torch_bias_field(x_4d[i].clone(), clip_to_input_range=clip))
    ref_bf = torch.stack(ref_bf_list, dim=0)
    monkeypatch.undo()
    assert torch.allclose(out_bf, ref_bf, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_bf_ip, ref_bf, atol=1e-6, rtol=1e-6)

    # 4. Additive & multiplicative noise (replay exact randn draws and per-sample mean/sigma)
    means_list = [-0.05, 0.0, 0.03, 0.08]
    sigmas_list = [0.02, 0.05, 0.08, 0.12]
    view_shape = (K,) + (1,) * ndim
    means_t = torch.tensor(means_list, device=device, dtype=torch.float32).view(*view_shape)
    sigmas_t = torch.tensor(sigmas_list, device=device, dtype=torch.float32).view(*view_shape)
    fixed_noise = torch.randn_like(x_4d)

    for batched_fn, single_fn in (
        (torch_additive_noise_batched, torch_additive_noise),
        (torch_multiplicative_noise_batched, torch_multiplicative_noise),
    ):
        for inplace in (False, True):
            monkeypatch.setattr(torch, "randn_like", lambda t: fixed_noise.clone())
            out_n = batched_fn(x_4d.clone(), means_t, sigmas_t, clip_to_input_range=clip, inplace=inplace)
            ref_n = []
            for i in range(K):
                monkeypatch.setattr(torch, "randn_like", lambda t, _i=i: fixed_noise[_i].clone())
                ref_n.append(single_fn(x_4d[i].clone(), means_list[i], sigmas_list[i], clip_to_input_range=clip))
            monkeypatch.undo()
            assert torch.allclose(out_n, torch.stack(ref_n, dim=0), atol=1e-6, rtol=1e-6)

    # 5. Gibbs ringing & Motion ghosting batched helpers vs per-sample functional ops
    cut_freqs = [6, 8, 10, 12]
    for ax in range(ndim):
        out_gr = _torch_gibbs_ringing_batched_axis(x_4d.clone(), cut_freqs, axis=ax, clip_to_input_range=clip)
        ref_gr = torch.stack(
            [
                torch_gibbs_ringing(x_4d[i].clone(), num_sample=cut_freqs[i], mode="rect", axes=[ax], clip_to_input_range=clip)
                for i in range(K)
            ],
            dim=0,
        )
        assert torch.allclose(out_gr, ref_gr, atol=1e-5, rtol=1e-5)

        alphas = [0.85, 0.88, 0.91, 0.94]
        out_mg = _torch_motion_ghosting_batched(x_4d.clone(), alphas, num_reps=3, axis=ax, clip_to_input_range=clip)
        ref_mg = torch.stack(
            [
                torch_motion_ghosting(x_4d[i].clone(), alpha=alphas[i], num_reps=3, axis=ax, clip_to_input_range=clip)
                for i in range(K)
            ],
            dim=0,
        )
        assert torch.allclose(out_mg, ref_mg, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. Spatial fast affine path equivalence tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("random_crop", [True, False])
@pytest.mark.parametrize("do_crop", [True, False])
@pytest.mark.parametrize("clip", [False, True])
def test_torch_spatial_affine_3d_equivalence(device, random_crop, do_crop, clip):
    torch.manual_seed(10)
    image = torch.randn((1, 44, 48, 40), device=device, dtype=torch.float32)
    label = torch.randint(0, 4, (1, 44, 48, 40), device=device, dtype=torch.long)
    kwargs = dict(
        patch_size=(28, 30, 26),
        p_rot=1.0,
        p_rot_per_axis=1.0,
        p_scale=1.0,
        x_rot=0.18,
        y_rot=-0.14,
        z_rot=0.22,
        scale_factor=1.12,
        clip_to_input_range=clip,
        do_crop=do_crop,
        random_crop=random_crop,
        seed=123,
    )
    ref_img, ref_lbl = _ref_torch_spatial_affine(image.clone(), label=label.clone(), **kwargs)
    opt_img, opt_lbl = torch_spatial(
        image.clone(),
        label=label.clone(),
        p_deform=0.0,
        alpha=0.0,
        sigma=1.0,
        **kwargs,
    )
    assert opt_img.shape == ref_img.shape
    assert torch.allclose(opt_img, ref_img, atol=5e-5, rtol=5e-5)
    assert opt_lbl.shape == ref_lbl.shape
    assert opt_lbl.dtype == label.dtype
    # Nearest-neighbor boundary ties can occasionally differ by 1 ULP in grid coords; check >=99.9% exact
    match_rate = (opt_lbl == ref_lbl).float().mean().item()
    assert match_rate > 0.999, f"3D label match rate too low: {match_rate}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("random_crop", [True, False])
@pytest.mark.parametrize("do_crop", [True, False])
def test_torch_spatial_affine_2d_equivalence(device, random_crop, do_crop):
    torch.manual_seed(11)
    image = torch.randn((2, 64, 72), device=device, dtype=torch.float32)
    label = torch.randint(0, 5, (2, 64, 72), device=device, dtype=torch.long)
    kwargs = dict(
        patch_size=(40, 44),
        p_rot=1.0,
        p_rot_per_axis=1.0,
        p_scale=1.0,
        x_rot=0.0,
        y_rot=0.0,
        z_rot=-0.25,
        scale_factor=0.9,
        clip_to_input_range=False,
        do_crop=do_crop,
        random_crop=random_crop,
        seed=456,
    )
    ref_img, ref_lbl = _ref_torch_spatial_affine(image.clone(), label=label.clone(), **kwargs)
    opt_img, opt_lbl = torch_spatial(
        image.clone(),
        label=label.clone(),
        p_deform=0.0,
        alpha=0.0,
        sigma=1.0,
        **kwargs,
    )
    assert opt_img.shape == ref_img.shape
    assert torch.allclose(opt_img, ref_img, atol=5e-5, rtol=5e-5)
    assert (opt_lbl == ref_lbl).float().mean().item() > 0.999


# ---------------------------------------------------------------------------
# 6. Primus.restore_full_sequence & Eva QKV tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_primus_restore_full_sequence_equivalence_and_grad(device, dtype):
    primus = Primus(
        input_channels=1,
        embed_dim=72,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=3,
        input_shape=(32, 32, 32),
        patch_drop_rate=0.6,
    ).to(device)
    # Use a non-zero mask_token to verify mask token placement too!
    primus.mask_token.copy_(torch.linspace(-1.0, 1.0, 72, device=device).view(1, 1, 72))

    B, num_patches, C = 4, 64, 72
    num_kept = 25
    keep_idx = torch.stack([torch.randperm(num_patches, device=device)[:num_kept] for _ in range(B)], dim=0)
    x = torch.randn((B, num_kept, C), device=device, dtype=dtype, requires_grad=True)

    restored, restored_mask = primus.restore_full_sequence(x, keep_idx, num_patches)
    assert restored.shape == (B, num_patches, C)
    assert restored.dtype == dtype  # Must NOT upcast bf16 to fp32!
    assert restored_mask.shape == (B, num_patches)
    assert restored_mask.dtype == torch.bool

    ref_restored, ref_mask = _ref_restore_full_sequence(
        primus.mask_token, x.detach().float(), keep_idx, num_patches
    )
    assert torch.equal(restored_mask, ref_mask)
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-6
    assert torch.allclose(restored.float(), ref_restored, atol=tol, rtol=tol)

    # Verify gradient flow
    restored.sum().backward()
    assert x.grad is not None
    assert torch.all(x.grad == 1.0)

    # keep_indices=None passthrough
    out_none, mask_none = primus.restore_full_sequence(x.detach(), None, num_patches)
    assert out_none is not None and mask_none is None


@pytest.mark.parametrize("device", DEVICES)
def test_eva_qkv_fused_equivalence_and_state_dict_conversion(device):
    torch.manual_seed(7)
    eva_unfused = Eva(
        embed_dim=72, depth=2, num_heads=3, ref_feat_shape=(4, 4, 4), qkv_fused=False
    ).to(device).eval()
    eva_fused = Eva(
        embed_dim=72, depth=2, num_heads=3, ref_feat_shape=(4, 4, 4), qkv_fused=True
    ).to(device).eval()

    # Load unfused checkpoint into fused Eva
    res = eva_fused.load_state_dict(eva_unfused.state_dict(), strict=True)
    assert len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0

    x = torch.randn((2, 64, 72), device=device)
    with torch.no_grad():
        y_unfused, _ = eva_unfused(x)
        y_fused, _ = eva_fused(x)
    assert torch.allclose(y_fused, y_unfused, atol=1e-5, rtol=1e-5)

    # Load fused checkpoint back into unfused Eva
    eva_unfused2 = Eva(
        embed_dim=72, depth=2, num_heads=3, ref_feat_shape=(4, 4, 4), qkv_fused=False
    ).to(device).eval()
    res2 = eva_unfused2.load_state_dict(eva_fused.state_dict(), strict=True)
    assert len(res2.missing_keys) == 0 and len(res2.unexpected_keys) == 0
    with torch.no_grad():
        y_unfused2, _ = eva_unfused2(x)
    assert torch.allclose(y_unfused2, y_unfused, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 7. Zero CUDA-CPU sync verification (strict sync_debug_mode="error")
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_cuda_cpu_syncs():
    device = torch.device("cuda")
    vol = torch.randn((32, 32, 32), device=device, dtype=torch.float32)
    img2d = torch.randn((32, 32), device=device, dtype=torch.float32)
    batch3d = torch.randn((4, 1, 32, 32, 32), device=device, dtype=torch.float32)
    batch2d = torch.randn((8, 1, 32, 32), device=device, dtype=torch.float32)

    # Warm up cuFFT/cuDNN plans before strict sync check
    _ = torch_gibbs_ringing(vol, num_sample=20, mode="rect", axes=[1])
    _ = torch_gibbs_ringing(vol, num_sample=12, mode="radial")
    _ = torch_motion_ghosting(vol, alpha=0.9, num_reps=3, axis=1)
    _ = blur_3D(vol, sigma=1.0)
    _ = torch_blur(img2d, sigma=1.0, clip_to_input_range=False)
    _ = Torch_Mask(ratio=0.6, token_size=[4])({"image": batch3d.clone()})
    _ = Torch_Blur(p_per_channel=1.0)({"image": batch3d.clone()})
    _ = Torch_Blur(p_per_channel=1.0)({"image": batch2d.clone()})
    _ = Torch_GibbsRinging(p_per_channel=1.0, cut_freq=(12, 20), axes=(0, 3))({"image": batch3d.clone()})
    _ = Torch_MotionGhosting(p_per_channel=1.0, axes=(0, 3))({"image": batch3d.clone()})
    _ = Torch_SimulateLowres(p_per_channel=1.0, p_per_axis=1.0)({"image": batch3d.clone()})

    primus = Primus(
        input_channels=1,
        embed_dim=72,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=3,
        input_shape=(32, 32, 32),
        patch_drop_rate=0.6,
    ).to(device)
    x_kept = torch.randn((4, 25, 72), device=device, dtype=torch.bfloat16)
    keep_idx = torch.stack([torch.randperm(64, device=device)[:25] for _ in range(4)], dim=0)

    with assert_no_cuda_sync():
        # Masking
        torch_mask(vol.clone(), 0.0, 0.6, [4])
        torch_mask_all_channels(batch3d[0].clone(), 0.0, 0.6, [4], reuse_mask=False)
        torch_mask_all_channels(batch3d[0].clone(), 0.0, 0.6, [4], reuse_mask=True)
        Torch_Mask(ratio=0.6, token_size=[4], batched=True)({"image": batch3d.clone()})
        Torch_Mask(ratio=0.6, token_size=[4], batched=True)({"image": batch2d.clone()})

        # Gibbs ringing (rect & radial, clip F & T)
        torch_gibbs_ringing(vol, num_sample=20, mode="rect", axes=[0, 1], clip_to_input_range=False)
        torch_gibbs_ringing(vol, num_sample=20, mode="rect", axes=[1], clip_to_input_range=True)
        torch_gibbs_ringing(vol, num_sample=12, mode="radial", clip_to_input_range=False)
        Torch_GibbsRinging(p_per_channel=1.0, cut_freq=(12, 20), axes=(0, 3))({"image": batch3d.clone()})

        # Motion ghosting
        torch_motion_ghosting(vol, alpha=0.9, num_reps=3, axis=1, clip_to_input_range=False)
        torch_motion_ghosting(vol, alpha=0.9, num_reps=3, axis=1, clip_to_input_range=True)
        Torch_MotionGhosting(p_per_channel=1.0, axes=(0, 3))({"image": batch3d.clone()})

        # Simulate lowres
        torch_simulate_lowres(vol, target_shape=(20, 32, 32), clip_to_input_range=False)
        torch_simulate_lowres(vol, target_shape=(20, 32, 32), clip_to_input_range=True)
        Torch_SimulateLowres(p_per_channel=1.0, p_per_axis=1.0, clip_to_input_range=True)({"image": batch3d.clone()})

        # Blur
        blur_3D(vol, sigma=1.0)
        torch_blur(vol, sigma=1.0, clip_to_input_range=False)
        torch_blur(vol, sigma=1.0, clip_to_input_range=True)
        Torch_Blur(p_per_channel=1.0, clip_to_input_range=False)({"image": batch3d.clone()})
        Torch_Blur(p_per_channel=1.0, clip_to_input_range=False)({"image": batch2d.clone()})

        # Bias field, Gamma, Noise
        torch_bias_field(vol, clip_to_input_range=False)
        Torch_BiasField(p_per_channel=1.0, clip_to_input_range=False)({"image": batch3d.clone()})
        Torch_BiasField(p_per_channel=0.5, clip_to_input_range=True)({"image": batch2d.clone()})
        torch_gamma(batch3d[0].clone(), per_channel=True, clip_to_input_range=True)
        Torch_Gamma(p_all_channel=1.0, per_channel=True, clip_to_input_range=False)({"image": batch3d.clone()})
        Torch_Gamma(p_all_channel=0.5, per_channel=False, clip_to_input_range=True)({"image": batch2d.clone()})
        torch_additive_noise(vol, 0.0, 0.01, clip_to_input_range=False)
        torch_multiplicative_noise(vol, 0.0, 0.01, clip_to_input_range=True)
        Torch_AdditiveNoise(p_per_channel=1.0)({"image": batch3d.clone()})
        Torch_MultiplicativeNoise(p_per_channel=0.5)({"image": batch2d.clone()})

        # Primus.restore_full_sequence
        primus.restore_full_sequence(x_kept, keep_idx, 64)


# ---------------------------------------------------------------------------
# 8. torch.compile (fullgraph=True, zero graph breaks) test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_primus_restore_full_sequence_torch_compile_no_graph_breaks(dtype):
    device = torch.device("cuda")
    primus = Primus(
        input_channels=1,
        embed_dim=72,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=3,
        input_shape=(32, 32, 32),
        patch_drop_rate=0.6,
    ).to(device)

    compiled_fn = torch.compile(primus.restore_full_sequence, fullgraph=True)
    B, num_patches, C = 4, 64, 72
    num_kept = 25
    keep_idx = torch.stack([torch.randperm(num_patches, device=device)[:num_kept] for _ in range(B)], dim=0)
    x = torch.randn((B, num_kept, C), device=device, dtype=dtype, requires_grad=True)

    restored, restored_mask = compiled_fn(x, keep_idx, num_patches)
    assert restored.shape == (B, num_patches, C)
    assert restored.dtype == dtype
    assert restored_mask.shape == (B, num_patches)
    assert restored_mask.dtype == torch.bool

    restored.sum().backward()
    assert x.grad is not None
    assert torch.all(x.grad == 1.0)

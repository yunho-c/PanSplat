from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jaxtyping import Float
from plyfile import PlyData, PlyElement
from torch import Tensor

from .types import Gaussians


def _detach_cpu(tensor: Tensor) -> Tensor:
    return tensor.detach().float().cpu().contiguous()


def _normalize_quaternion(quaternion: Tensor, eps: float = 1e-8) -> Tensor:
    return quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(eps)


def _matrix_to_quaternion_wxyz(
    matrices: Float[Tensor, "gaussian 3 3"],
) -> Float[Tensor, "gaussian 4"]:
    """Convert rotation matrices to normalized quaternions in wxyz order."""
    m = matrices
    q = torch.empty((*m.shape[:-2], 4), dtype=m.dtype, device=m.device)

    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    positive_trace = trace > 0

    if positive_trace.any():
        t = trace[positive_trace]
        s = torch.sqrt(t + 1.0) * 2
        mp = m[positive_trace]
        q[positive_trace, 0] = 0.25 * s
        q[positive_trace, 1] = (mp[..., 2, 1] - mp[..., 1, 2]) / s
        q[positive_trace, 2] = (mp[..., 0, 2] - mp[..., 2, 0]) / s
        q[positive_trace, 3] = (mp[..., 1, 0] - mp[..., 0, 1]) / s

    remaining = ~positive_trace
    if remaining.any():
        mr = m[remaining]
        qr = q[remaining]
        idx = torch.argmax(
            torch.stack((mr[..., 0, 0], mr[..., 1, 1], mr[..., 2, 2]), dim=-1),
            dim=-1,
        )

        x_largest = idx == 0
        if x_largest.any():
            mx = mr[x_largest]
            s = torch.sqrt(1.0 + mx[..., 0, 0] - mx[..., 1, 1] - mx[..., 2, 2]) * 2
            qr[x_largest, 0] = (mx[..., 2, 1] - mx[..., 1, 2]) / s
            qr[x_largest, 1] = 0.25 * s
            qr[x_largest, 2] = (mx[..., 0, 1] + mx[..., 1, 0]) / s
            qr[x_largest, 3] = (mx[..., 0, 2] + mx[..., 2, 0]) / s

        y_largest = idx == 1
        if y_largest.any():
            my = mr[y_largest]
            s = torch.sqrt(1.0 + my[..., 1, 1] - my[..., 0, 0] - my[..., 2, 2]) * 2
            qr[y_largest, 0] = (my[..., 0, 2] - my[..., 2, 0]) / s
            qr[y_largest, 1] = (my[..., 0, 1] + my[..., 1, 0]) / s
            qr[y_largest, 2] = 0.25 * s
            qr[y_largest, 3] = (my[..., 1, 2] + my[..., 2, 1]) / s

        z_largest = idx == 2
        if z_largest.any():
            mz = mr[z_largest]
            s = torch.sqrt(1.0 + mz[..., 2, 2] - mz[..., 0, 0] - mz[..., 1, 1]) * 2
            qr[z_largest, 0] = (mz[..., 1, 0] - mz[..., 0, 1]) / s
            qr[z_largest, 1] = (mz[..., 0, 2] + mz[..., 2, 0]) / s
            qr[z_largest, 2] = (mz[..., 1, 2] + mz[..., 2, 1]) / s
            qr[z_largest, 3] = 0.25 * s

        q[remaining] = qr

    return _normalize_quaternion(q)


def decompose_covariances(
    covariances: Float[Tensor, "gaussian 3 3"],
    eps: float = 1e-8,
) -> tuple[Float[Tensor, "gaussian 3"], Float[Tensor, "gaussian 4"]]:
    """Return positive scales and wxyz rotations from covariance matrices."""
    covariances = (covariances + covariances.transpose(-1, -2)) * 0.5
    eigenvalues, eigenvectors = torch.linalg.eigh(covariances)
    eigenvalues = eigenvalues.clamp_min(eps)

    determinant = torch.linalg.det(eigenvectors)
    if (determinant < 0).any():
        eigenvectors = eigenvectors.clone()
        eigenvectors[determinant < 0, :, 0] *= -1

    scales = torch.sqrt(eigenvalues)
    rotations = _matrix_to_quaternion_wxyz(eigenvectors)
    return scales, rotations


def _normalization_transform(
    means: Float[Tensor, "gaussian 3"],
    enabled: bool,
    eps: float = 1e-8,
) -> tuple[Float[Tensor, " 3"], float]:
    if not enabled:
        return torch.zeros(3, dtype=means.dtype), 1.0

    center = means.median(dim=0).values
    centered = means - center
    scale = centered.abs().quantile(0.95, dim=0).max().item()
    if scale < eps:
        scale = 1.0
    return center, scale


GaussianExportInput = Gaussians | list["GaussianExportInput"]


def _flatten_gaussian_inputs(gaussians: GaussianExportInput) -> list[Gaussians]:
    if isinstance(gaussians, Gaussians):
        return [gaussians]
    flattened: list[Gaussians] = []
    for item in gaussians:
        flattened.extend(_flatten_gaussian_inputs(item))
    return flattened


def _as_single_gaussians(gaussians: GaussianExportInput) -> tuple[Gaussians, int]:
    flattened = _flatten_gaussian_inputs(gaussians)
    if len(flattened) == 0:
        raise ValueError("No Gaussians were provided for export.")
    if len(flattened) == 1:
        return flattened[0], 1
    return Gaussians.from_list(flattened), len(flattened)


def _select_batch(gaussians: Gaussians, batch_index: int = 0) -> Gaussians:
    return Gaussians(
        means=gaussians.means[batch_index : batch_index + 1],
        covariances=gaussians.covariances[batch_index : batch_index + 1],
        harmonics=gaussians.harmonics[batch_index : batch_index + 1],
        opacities=gaussians.opacities[batch_index : batch_index + 1],
    )


def _filter_opacity(
    gaussians: Gaussians,
    min_opacity: float | None,
) -> Gaussians:
    if min_opacity is None:
        return gaussians

    keep = gaussians.opacities[0] >= min_opacity
    return Gaussians(
        means=gaussians.means[:, keep],
        covariances=gaussians.covariances[:, keep],
        harmonics=gaussians.harmonics[:, keep],
        opacities=gaussians.opacities[:, keep],
    )


def _sh_degree_to_count(degree: int | None, available_count: int) -> int:
    if degree is None:
        return available_count
    return min((degree + 1) ** 2, available_count)


def _ply_attributes(num_rest: int) -> list[str]:
    attributes = ["x", "y", "z", "nx", "ny", "nz"]
    attributes.extend(f"f_dc_{i}" for i in range(3))
    attributes.extend(f"f_rest_{i}" for i in range(num_rest))
    attributes.append("opacity")
    attributes.extend(f"scale_{i}" for i in range(3))
    attributes.extend(f"rot_{i}" for i in range(4))
    return attributes


def export_gaussians_raw(
    gaussians: GaussianExportInput,
    path: Path,
    metadata: dict[str, Any] | None = None,
    batch_index: int = 0,
    min_opacity: float | None = None,
) -> None:
    gaussians, source_set_count = _as_single_gaussians(gaussians)
    gaussians = _filter_opacity(_select_batch(gaussians, batch_index), min_opacity)
    metadata = {**(metadata or {}), "source_gaussian_set_count": source_set_count}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "means": _detach_cpu(gaussians.means[0]),
            "covariances": _detach_cpu(gaussians.covariances[0]),
            "harmonics": _detach_cpu(gaussians.harmonics[0]),
            "opacities": _detach_cpu(gaussians.opacities[0]),
            "metadata": metadata,
        },
        path,
    )


def export_gaussians_ply(
    gaussians: GaussianExportInput,
    path: Path,
    metadata_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
    batch_index: int = 0,
    sh_degree: int | None = 3,
    viewer_transform: bool = True,
    min_opacity: float | None = None,
) -> dict[str, Any]:
    gaussians, source_set_count = _as_single_gaussians(gaussians)
    gaussians = _filter_opacity(_select_batch(gaussians, batch_index), min_opacity)

    means = _detach_cpu(gaussians.means[0])
    covariances = _detach_cpu(gaussians.covariances[0])
    harmonics = _detach_cpu(gaussians.harmonics[0])
    opacities = _detach_cpu(gaussians.opacities[0]).clamp(1e-6, 1 - 1e-6)
    if means.shape[0] == 0:
        raise ValueError("No Gaussians remain after opacity filtering.")

    center, scale_factor = _normalization_transform(means, viewer_transform)
    means = (means - center) / scale_factor
    covariances = covariances / (scale_factor**2)
    scales, rotations = decompose_covariances(covariances)

    sh_count = _sh_degree_to_count(sh_degree, harmonics.shape[-1])
    harmonics = harmonics[..., :sh_count]
    f_dc = harmonics[..., 0]
    f_rest = harmonics[..., 1:].reshape(harmonics.shape[0], -1)

    attributes = (
        means.numpy(),
        torch.zeros_like(means).numpy(),
        f_dc.numpy(),
        f_rest.numpy(),
        torch.logit(opacities)[..., None].numpy(),
        scales.clamp_min(1e-8).log().numpy(),
        rotations.numpy(),
    )
    attributes = np.concatenate(attributes, axis=1).astype(np.float32)

    dtype = [(name, "f4") for name in _ply_attributes(f_rest.shape[1])]
    elements = np.empty(means.shape[0], dtype=dtype)
    elements[:] = list(map(tuple, attributes))

    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData(
        [PlyElement.describe(elements, "vertex")],
        text=False,
        byte_order="<",
    ).write(path)

    export_metadata = {
        **(metadata or {}),
        "format": "3dgs_ply",
        "num_gaussians": int(means.shape[0]),
        "source_gaussian_set_count": source_set_count,
        "harmonic_count": int(sh_count),
        "exported_sh_degree": int(round(sh_count**0.5 - 1)),
        "viewer_transform": bool(viewer_transform),
        "viewer_transform_center": center.tolist(),
        "viewer_transform_scale": float(scale_factor),
        "min_opacity": min_opacity,
        "raw_coordinate_note": (
            "The PLY may be normalized for viewer convenience. "
            "Use the raw .pt export for original PanSplat coordinates."
        ),
    }
    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(export_metadata, indent=2) + "\n")
    return export_metadata


def export_gaussians(
    gaussians: GaussianExportInput,
    output_prefix: Path,
    formats: list[str],
    metadata: dict[str, Any] | None = None,
    batch_index: int = 0,
    sh_degree: int | None = 3,
    viewer_transform: bool = True,
    min_opacity: float | None = None,
) -> None:
    normalized_formats = {fmt.lower() for fmt in formats}
    metadata = metadata or {}

    if "raw" in normalized_formats or "pt" in normalized_formats:
        export_gaussians_raw(
            gaussians,
            output_prefix.with_suffix(".pt"),
            metadata,
            batch_index=batch_index,
            min_opacity=min_opacity,
        )

    if "ply" in normalized_formats:
        export_gaussians_ply(
            gaussians,
            output_prefix.with_suffix(".ply"),
            output_prefix.with_name(f"{output_prefix.name}_metadata.json"),
            metadata,
            batch_index=batch_index,
            sh_degree=sh_degree,
            viewer_transform=viewer_transform,
            min_opacity=min_opacity,
        )

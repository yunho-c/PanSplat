# 3DGS Export

PanSplat can save the Gaussian representation predicted by the encoder in
addition to rendered panorama images and videos.

## Enable Export

Add these Hydra overrides to a demo command:

```bash
predict.export_gaussians=true predict.export_formats='[ply,raw]'
```

Example:

```bash
python -m src.paper.demo +experiment=pansplat-512-360loc \
  ++model.weights_path=logs/ls933m5x/checkpoints/last.ckpt \
  mode=predict dataset=streetview \
  predict.export_gaussians=true \
  predict.export_formats='[ply,raw]'
```

For `mode=predict`, each context pair writes:

```text
outputs/.../<scene>-<context_indices>/
  gaussians.ply
  gaussians.pt
  gaussians_metadata.json
```

For sequence rendering, each segment writes files named
`gaussians_<context_indices>.*`.

## Formats

`ply` writes a binary little-endian 3D Gaussian Splatting PLY with standard
fields:

```text
x, y, z
nx, ny, nz
f_dc_*
f_rest_*
opacity
scale_*
rot_*
```

The PLY stores opacity and scale in the standard 3DGS parameterization:
`opacity` is logit alpha, and `scale_*` is log scale. Rotations are written as
`rot_0..3` in `wxyz` quaternion order.

`raw` writes a PyTorch `.pt` file with PanSplat tensors:

```text
means
covariances
harmonics
opacities
metadata
```

Use the raw export when you need lossless PanSplat coordinates and all available
spherical harmonics. Use PLY when you want broad viewer/editor compatibility.

## Viewer Compatibility

PLY export normalizes the scene by default so viewers get a centered,
manageable-scale asset. The transform is recorded in `gaussians_metadata.json`.
The raw `.pt` export is not normalized.

The default PLY SH degree is 3, which is the common viewer interchange target.
PanSplat may internally predict more coefficients; those are preserved in the
raw `.pt` export.

Useful overrides:

```bash
predict.export_sh_degree=3
predict.export_viewer_transform=true
predict.export_min_opacity=0.01
```

To use PlayCanvas tooling, import `gaussians.ply` into SuperSplat or convert it
with SplatTransform:

```bash
npx @playcanvas/splat-transform gaussians.ply gaussians.sog
```

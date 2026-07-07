# Street-Level Panorama Inputs

PanSplat expects two wide-baseline 360-degree panoramas plus camera-to-world
poses. Ordinary perspective street photos are not sufficient unless they have
already been stitched or projected into equirectangular panoramas.

## Dataset Layout

The `streetview` dataset adapter reads scenes from `datasets/streetview`:

```text
datasets/streetview/<scene>/
  image/
    000000.jpg
    000001.jpg
    000002.jpg
  frame_trajectory.txt
  scale.txt
```

`frame_trajectory.txt` contains one camera-to-world pose per image. Each row is
either a flattened KITTI-style `3x4` matrix with 12 values, or a flattened `4x4`
matrix with 16 values. `scale.txt` is optional and defaults to no extra scale.

The adapter also accepts a `camera_pose.json` file instead of
`frame_trajectory.txt`. The JSON keys must be image filenames under `image/` or
`images/`, and each value must be a `3x4` or `4x4` pose matrix.

## Build From Metadata

Use the helper script when you have ordered panorama images and metadata:

```bash
python scripts/build_streetview_dataset.py \
  --metadata path/to/metadata.csv \
  --image-root path/to/panoramas \
  --output-root datasets/streetview \
  --scene-name my_route
```

The metadata file may be CSV, JSON, or JSONL. Every row needs an image path in
one of these fields:

```text
image_path, path, filename, file
```

Preferred pose fields are explicit camera-to-world matrix columns:

```text
pose_00 ... pose_23
```

If matrix columns are unavailable, the script can create approximate poses from
local coordinates or GPS:

```text
x, y, z, heading_deg
latitude, longitude, altitude, heading_deg
latitude, longitude, altitude, compass_angle
```

Optional fields are `pitch_deg` and `roll_deg`. GPS/heading-derived poses are a
rough fallback; SLAM/SfM or provider pose matrices are more reliable.

## Run Inference

Use the real-world fine-tuned checkpoint and override the dataset:

```bash
python -m src.paper.demo +experiment=pansplat-512-360loc \
  ++model.weights_path=logs/ls933m5x/checkpoints/last.ckpt \
  mode=predict dataset=streetview
```

For 4K output, use the 2048 experiment and checkpoint after confirming the
512-resolution path works:

```bash
python -m src.paper.demo +experiment=pansplat-2048-360loc \
  ++model.weights_path=logs/115k3hnu/checkpoints/last.ckpt \
  mode=predict dataset=streetview
```

Outputs are written to Hydra's `outputs/YYYY-MM-DD/HH-MM-SS` directory.

## Notes For Google Street View And Mapillary

Check the provider's terms before downloading, caching, processing, or
redistributing imagery. PanSplat works best with true equirectangular panoramas,
consistent camera orientation, and translation baselines between viewpoints. If
the input only contains static perspective views or GPS points without accurate
orientation, expect unstable geometry and lower-quality renderings.

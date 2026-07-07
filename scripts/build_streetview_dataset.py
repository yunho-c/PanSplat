#!/usr/bin/env python3
"""Build a PanSplat streetview dataset from ordered panorama metadata.

Expected output:

    datasets/streetview/<scene>/
      image/000000.jpg
      image/000001.jpg
      frame_trajectory.txt
      scale.txt
      manifest.json

Input metadata may be CSV, JSON, or JSONL. Every row needs an image path in one
of these fields: image_path, path, filename, file.

Preferred pose input is an explicit camera-to-world matrix:
  pose_00 ... pose_23 for 3x4, or pose_00 ... pose_33 for 4x4.

Fallback pose input is position plus heading:
  x,y,z or longitude,latitude,altitude
  heading_deg or yaw_deg
  optional pitch_deg, roll_deg
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np


IMAGE_KEYS = ("image_path", "path", "filename", "file")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("datasets/streetview"))
    parser.add_argument("--scene-name", required=True)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Base directory for relative image paths in metadata.",
    )
    parser.add_argument(
        "--link",
        action="store_true",
        help="Symlink images instead of copying them.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Value written to scale.txt and applied by the dataset at load time.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    if suffix == ".jsonl":
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("images", "frames", "rows"):
                if key in data:
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError(
                "JSON metadata must be a list or contain images/frames/rows."
            )
        return data
    raise ValueError("Metadata must be .csv, .json, or .jsonl.")


def value(row: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] not in ("", None):
            return row[key]
    return default


def as_float(row: dict[str, Any], *keys: str, default: float = 0.0) -> float:
    return float(value(row, *keys, default=default))


def image_path(row: dict[str, Any], image_root: Path | None) -> Path:
    raw = value(row, *IMAGE_KEYS)
    if raw is None:
        raise ValueError(f"Missing image path field. Tried: {', '.join(IMAGE_KEYS)}")
    path = Path(raw)
    if not path.is_absolute() and image_root is not None:
        path = image_root / path
    return path


def pose_from_matrix_columns(row: dict[str, Any]) -> np.ndarray | None:
    values_3x4 = [value(row, f"pose_{r}{c}") for r in range(3) for c in range(4)]
    if all(v is not None for v in values_3x4):
        return np.asarray(values_3x4, dtype=np.float32).reshape(3, 4)

    values_4x4 = [value(row, f"pose_{r}{c}") for r in range(4) for c in range(4)]
    if all(v is not None for v in values_4x4):
        return np.asarray(values_4x4, dtype=np.float32).reshape(4, 4)[:3]

    return None


def enu_from_geodetic(rows: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    lat0 = math.radians(as_float(rows[0], "latitude", "lat"))
    lon0 = math.radians(as_float(rows[0], "longitude", "lon", "lng"))
    earth_radius = 6378137.0
    coords = []
    for row in rows:
        lat = math.radians(as_float(row, "latitude", "lat"))
        lon = math.radians(as_float(row, "longitude", "lon", "lng"))
        alt = as_float(row, "altitude", "alt", "z", default=0.0)
        east = (lon - lon0) * math.cos(lat0) * earth_radius
        north = (lat - lat0) * earth_radius
        coords.append((east, alt, north))
    return coords


def rotation_from_heading(row: dict[str, Any]) -> np.ndarray:
    heading = math.radians(as_float(row, "heading_deg", "yaw_deg", "compass_angle"))
    pitch = math.radians(as_float(row, "pitch_deg", default=0.0))
    roll = math.radians(as_float(row, "roll_deg", default=0.0))

    forward = np.array([math.sin(heading), 0.0, math.cos(heading)], dtype=np.float32)
    right = np.array([math.cos(heading), 0.0, -math.sin(heading)], dtype=np.float32)
    down = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    base = np.stack([right, down, forward], axis=1)

    cx, sx = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(roll), math.sin(roll)
    pitch_rot = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    roll_rot = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float32)
    return base @ pitch_rot @ roll_rot


def poses_from_rows(rows: list[dict[str, Any]]) -> np.ndarray:
    matrix_poses = [pose_from_matrix_columns(row) for row in rows]
    if all(pose is not None for pose in matrix_poses):
        return np.stack(matrix_poses).astype(np.float32)

    if all(value(row, "x") is not None for row in rows):
        positions = [
            (
                as_float(row, "x"),
                as_float(row, "y", default=0.0),
                as_float(row, "z"),
            )
            for row in rows
        ]
    elif all(value(row, "latitude", "lat") is not None for row in rows):
        positions = enu_from_geodetic(rows)
    else:
        raise ValueError(
            "Rows must contain pose matrix columns, local x/y/z, or latitude/longitude."
        )

    poses = []
    for row, position in zip(rows, positions):
        pose = np.eye(4, dtype=np.float32)[:3]
        pose[:3, :3] = rotation_from_heading(row)
        pose[:3, 3] = np.asarray(position, dtype=np.float32)
        poses.append(pose)
    return np.stack(poses).astype(np.float32)


def copy_or_link(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> None:
    args = parse_args()
    rows = load_rows(args.metadata)
    if len(rows) < 3:
        raise ValueError("Provide at least three panoramas so bounded sampling can work.")

    scene_dir = args.output_root / args.scene_name
    image_dir = scene_dir / "image"
    image_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [image_path(row, args.image_root) for row in rows]
    for path in image_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    output_images = []
    for idx, src in enumerate(image_paths):
        dst = image_dir / f"{idx:06d}{src.suffix.lower()}"
        copy_or_link(src, dst, args.link)
        output_images.append(dst.name)

    poses = poses_from_rows(rows)
    np.savetxt(scene_dir / "frame_trajectory.txt", poses.reshape(len(poses), 12))
    (scene_dir / "scale.txt").write_text(f"{args.scale}\n")
    (scene_dir / "manifest.json").write_text(
        json.dumps(
            {
                "scene": args.scene_name,
                "images": output_images,
                "metadata": str(args.metadata),
                "pose_format": "camera-to-world 3x4, one flattened row per image",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {len(rows)} frames to {scene_dir}")


if __name__ == "__main__":
    main()

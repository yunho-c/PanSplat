from dataclasses import dataclass
from functools import cached_property
import json
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float
from PIL import Image
from torch import Tensor
from torch.utils.data import IterableDataset

from .dataset import DatasetCfgCommon
from .types import Stage
from .view_sampler import ViewSampler
from src.model.encoder.unifuse.datasets.util import Equirec2Cube


@dataclass
class DatasetStreetviewCfg(DatasetCfgCommon):
    name: Literal["streetview"]
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    test_chunk_interval: int
    train_times_per_scene: int
    skip_bad_shape: bool = True
    near: float = -1.0
    far: float = -1.0
    baseline_scale_bounds: bool = True
    shuffle_val: bool = False
    cache_images: bool = True


class DatasetStreetview(IterableDataset):
    cfg: DatasetStreetviewCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    data: list[Path]
    near: float = 0.1
    far: float = 1000.0

    def __init__(
        self,
        cfg: DatasetStreetviewCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()

        if cfg.near != -1:
            self.near = cfg.near
        if cfg.far != -1:
            self.far = cfg.far

        assert len(cfg.roots) == 1
        root = cfg.roots[0]
        if self.cfg.overfit_to_scene is not None:
            self.data = [root / self.cfg.overfit_to_scene]
        else:
            if not root.exists():
                raise FileNotFoundError(
                    f"Streetview dataset root does not exist: {root}"
                )
            self.data = [
                scene
                for scene in root.iterdir()
                if scene.is_dir() and self._has_pose_file(scene)
            ]
            self.data.sort()

        self.e2c_mono = Equirec2Cube(512, 1024, 256)
        self.times_per_scene = (
            self.cfg.train_times_per_scene
            if self.stage == "train"
            else self.view_sampler.cfg.test_times_per_scene
        )
        self.load_images = True

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def _has_pose_file(self, scene_path: Path) -> bool:
        return (scene_path / "frame_trajectory.txt").exists() or (
            scene_path / "camera_pose.json"
        ).exists()

    def _image_dir(self, scene_path: Path) -> Path:
        for name in ("image", "images"):
            image_dir = scene_path / name
            if image_dir.exists():
                return image_dir
        raise FileNotFoundError(
            f"Expected an 'image' or 'images' directory in {scene_path}."
        )

    def _image_files(self, scene_path: Path) -> list[Path]:
        suffixes = {".jpg", ".jpeg", ".png", ".webp"}
        files = [
            path
            for path in self._image_dir(scene_path).iterdir()
            if path.is_file() and path.suffix.lower() in suffixes
        ]
        files.sort()
        if len(files) == 0:
            raise FileNotFoundError(
                f"No panorama images found in {self._image_dir(scene_path)}."
            )
        return files

    def _as_c2w(self, poses: Tensor) -> Tensor:
        if poses.ndim != 3:
            raise ValueError("Pose tensor must have shape (frames, 3|4, 4).")
        if poses.shape[-2:] == (4, 4):
            return poses.float()
        if poses.shape[-2:] == (3, 4):
            c2w = repeat(
                torch.eye(4, dtype=torch.float32),
                "h w -> b h w",
                b=poses.shape[0],
            ).clone()
            c2w[:, :3] = poses.float()
            return c2w
        raise ValueError("Poses must be stored as 3x4 or 4x4 matrices.")

    def load_extrinsics(self, scene_path: Path) -> tuple[list[Path], Tensor]:
        if (scene_path / "camera_pose.json").exists():
            with open(scene_path / "camera_pose.json") as f:
                camera_pose = json.load(f)
            frames = [
                self._image_dir(scene_path) / frame for frame in camera_pose.keys()
            ]
            poses = torch.tensor(list(camera_pose.values()), dtype=torch.float32)
            extrinsics = self._as_c2w(poses)
            if len(frames) != len(extrinsics):
                raise ValueError(
                    f"{scene_path} has {len(frames)} images but "
                    f"{len(extrinsics)} poses."
                )
            return frames, extrinsics

        frames = self._image_files(scene_path)
        poses = np.loadtxt(scene_path / "frame_trajectory.txt")
        poses = np.atleast_2d(poses)
        if poses.shape[1] == 12:
            poses = poses.reshape(-1, 3, 4)
        elif poses.shape[1] == 16:
            poses = poses.reshape(-1, 4, 4)
        else:
            raise ValueError(
                "frame_trajectory.txt must contain 12-value KITTI 3x4 rows "
                "or 16-value 4x4 rows."
            )
        extrinsics = self._as_c2w(torch.tensor(poses, dtype=torch.float32))
        if len(frames) != len(extrinsics):
            raise ValueError(
                f"{scene_path} has {len(frames)} images but {len(extrinsics)} poses."
            )
        return frames, extrinsics

    @cached_property
    def total_frames(self):
        extrinsics = [self.load_extrinsics(scene)[1] for scene in self.data]
        return sum(len(e) for e in extrinsics)

    def __iter__(self):
        if self.stage in (("train", "val") if self.cfg.shuffle_val else ("train",)):
            self.data = self.shuffle(self.data)

        worker_info = torch.utils.data.get_worker_info()
        if self.stage != "train" and worker_info is not None:
            self.data = [
                scene
                for data_idx, scene in enumerate(self.data)
                if data_idx % worker_info.num_workers == worker_info.id
            ]

        for scene_path in self.data:
            frames, extrinsics_orig = self.load_extrinsics(scene_path)
            scene = scene_path.name
            scale_file = scene_path / "scale.txt"
            if scale_file.exists():
                extrinsics_orig[:, :3, 3] *= float(np.loadtxt(scale_file))

            if self.cfg.cache_images and self.stage == "train" and self.load_images:
                images = self.convert_images(frames)

            for i in range(self.times_per_scene):
                context_indices, target_indices = self.view_sampler.sample(
                    scene,
                    extrinsics_orig,
                    i=i,
                )
                if context_indices is None:
                    break

                load_target = (target_indices >= 0).all()
                if not load_target:
                    target_indices = []

                context_extrinsics = extrinsics_orig[context_indices]
                if load_target:
                    target_extrinsics = extrinsics_orig[target_indices]

                if context_extrinsics.shape[0] == 2 and self.cfg.make_baseline_1:
                    a, b = context_extrinsics[:, :3, 3]
                    scale = (a - b).norm()
                    if scale < self.cfg.baseline_epsilon:
                        print(
                            f"Skipped {scene} because of insufficient baseline "
                            f"{scale:.6f}"
                        )
                        continue
                    context_extrinsics[:, :3, 3] /= scale
                    if load_target:
                        target_extrinsics[:, :3, 3] /= scale
                else:
                    scale = 1

                intrinsics = torch.eye(3, dtype=torch.float32)
                intrinsics[0, 0] = 0.25
                intrinsics[1, 1] = 0.5
                intrinsics[0, 2] = 0.5
                intrinsics[1, 2] = 0.5

                nf_scale = scale if self.cfg.baseline_scale_bounds else 1.0
                data = {
                    "context": {
                        "extrinsics": context_extrinsics,
                        "intrinsics": repeat(
                            intrinsics,
                            "h w -> b h w",
                            b=len(context_indices),
                        ),
                        "near": self.get_bound("near", len(context_indices)) / nf_scale,
                        "far": self.get_bound("far", len(context_indices)) / nf_scale,
                        "index": context_indices,
                    },
                    "scene": scene,
                }
                if load_target:
                    data["target"] = {
                        "extrinsics": target_extrinsics,
                        "intrinsics": repeat(
                            intrinsics,
                            "h w -> b h w",
                            b=len(target_indices),
                        ),
                        "near": self.get_bound("near", len(target_indices)) / nf_scale,
                        "far": self.get_bound("far", len(target_indices)) / nf_scale,
                        "index": target_indices,
                    }

                if self.load_images:
                    if self.cfg.cache_images and self.stage == "train":
                        context_images = images[context_indices]
                        if load_target:
                            target_images = images[target_indices]
                    else:
                        context_images = self.convert_images(
                            [frames[i] for i in context_indices]
                        )
                        if load_target:
                            target_images = self.convert_images(
                                [frames[i] for i in target_indices]
                            )

                    mono_images = F.interpolate(
                        context_images,
                        size=(256, 512),
                        mode="bilinear",
                    )
                    mono_images = F.interpolate(
                        mono_images,
                        size=(512, 1024),
                        mode="bilinear",
                    )

                    cube_image = []
                    for image in mono_images:
                        image = image.numpy()
                        image = rearrange(image, "c h w -> h w c")
                        cube_image.append(self.e2c_mono.run(image))
                    cube_image = np.stack(cube_image)
                    cube_image = rearrange(cube_image, "v h w c -> v c h w")

                    data["context"]["image"] = context_images
                    data["context"]["mono_image"] = mono_images
                    data["context"]["cube_image"] = cube_image
                    if load_target:
                        data["target"]["image"] = target_images

                yield data

    def convert_images(
        self,
        images: list[str | Path],
    ):
        torch_images = []
        for image in images:
            image = Image.open(image).convert("RGB")
            image = image.resize(self.cfg.image_shape[::-1], Image.LANCZOS)
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __len__(self) -> int:
        return len(self.data) * self.times_per_scene

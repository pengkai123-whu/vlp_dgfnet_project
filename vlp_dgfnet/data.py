"""Trajectory-disjoint access to precomputed time-frequency features."""

from pathlib import Path

import torch
from torch.utils.data import Dataset


class TrajectoryDataset(Dataset):
    """Read CWT features while keeping each trajectory as a distinct file."""
    def __init__(self, data_dir: Path, trajectories: list[int]):
        self.parts = []
        self.index = []
        for trajectory in trajectories:
            # Place processed TrainData{trajectory}.pth files in data_dir;
            # see the data layout in the project README.
            path = data_dir / f"TrainData{trajectory}.pth"
            if not path.is_file():
                raise FileNotFoundError(path)
            # mmap keeps the full 2 x 64 x 1000 feature set off the Python heap.
            part = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            required = {"cwt_images", "labels", "positions"}
            if not required.issubset(part):
                raise ValueError(f"{path}: missing {required - set(part)}")
            x, d, p = (part[key] for key in ("cwt_images", "labels", "positions"))
            if x.ndim != 4 or x.shape[1:] != (2, 64, 1000):
                raise ValueError(f"{path}: expected CWT [N,2,64,1000], got {tuple(x.shape)}")
            if d.shape != (len(x), 8) or p.shape != (len(x), 2):
                raise ValueError(f"{path}: distance/position shape mismatch")
            part_id = len(self.parts)
            self.parts.append((x, d, p))
            self.index.extend((part_id, i) for i in range(len(x)))
        if not self.index:
            raise ValueError("Empty trajectory split")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int):
        part_id, row_id = self.index[index]
        x, d, p = self.parts[part_id]
        return x[row_id], d[row_id], p[row_id]

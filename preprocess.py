"""Build dual-channel CWT features from CEEMDAN IMF tensors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pywt
import torch


# Default data placement is documented in README.md: ../data/raw/... relative
# to this project directory. Use --input-dir/--position-dir to override it.
ROOT = Path(__file__).resolve().parent.parent


def cwt_pair(
    imfs: np.ndarray,
    scales: np.ndarray,
    wavelet: str,
    sampling_period: float,
) -> np.ndarray:
    """Return raw and IMF1-filtered log-magnitude CWT maps."""
    raw = imfs.sum(axis=0)
    filtered = imfs[1:].sum(axis=0)
    channels = []
    for signal in (raw, filtered):
        coeffs, _ = pywt.cwt(signal, scales, wavelet, sampling_period=sampling_period)
        channels.append(np.log1p(np.abs(coeffs)).astype(np.float32))
    return np.stack(channels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "config.json")
    parser.add_argument("--trajectory", type=int, required=True, choices=range(1, 10))
    # Place CEEMDAN files TrainData1.pth ... TrainData9.pth in this directory.
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "raw" / "train_data")
    # Place matching Traindata1.txt ... Traindata9.txt files here when positions
    # are not already included in the corresponding .pth file.
    parser.add_argument("--position-dir", type=Path, default=ROOT / "data" / "raw" / "data_with_position" / "Traindata")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "preprocessed")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    wavelet, num_scales = config["wavelet"], config["cwt_scales"]
    sampling_period = 1.0 / config["sampling_hz"]
    source = args.input_dir / f"TrainData{args.trajectory}.pth"
    position_file = args.position_dir / f"Traindata{args.trajectory}.txt"
    destination = args.output_dir / source.name
    if destination.exists() and not args.overwrite:
        raise FileExistsError(f"{destination} exists; pass --overwrite to replace it")
    try:
        data = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    except RuntimeError as exc:
        if "mmap can only be used" not in str(exc):
            raise
        # Some IMF files use PyTorch's legacy serialization format.
        data = torch.load(source, map_location="cpu", weights_only=True)
    imfs = data["signals"]
    labels = data["d_true"]
    if "positions" in data:
        positions = data["positions"].detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        positions = np.loadtxt(position_file, usecols=(1032, 1033), dtype=np.float32, ndmin=2)
    if len(imfs) != len(labels) or len(imfs) != len(positions):
        raise ValueError("IMFs, ranging labels, and positions must have the same number of rows")
    if imfs.shape[1:] != (5, config["window_samples"]) or labels.shape[1:] != (8,) or positions.shape[1:] != (2,):
        raise ValueError("Unexpected raw file shapes")
    count = len(imfs)
    fc = pywt.central_frequency(wavelet)
    scales = 2 * fc * num_scales / np.arange(num_scales, 0, -1)
    images = np.stack([
        cwt_pair(imfs[i].numpy(), scales, wavelet, sampling_period)
        for i in range(count)
    ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cwt_images": torch.from_numpy(images),
                "labels": labels[:count].clone(),
                "positions": torch.from_numpy(positions[:count].copy())}, destination)
    print(f"Saved {count} samples to {destination}")


if __name__ == "__main__":
    main()

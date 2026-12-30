"""Train and evaluate the two-stage VLP-DGFNet positioning pipeline."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from vlp_dgfnet.data import TrajectoryDataset
from vlp_dgfnet.models import DynamicGraphNet, RangingNet


ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    """Resolve the data path and reject overlapping trajectory splits."""
    config = json.loads(path.read_text(encoding="utf-8"))
    split_values = [config[f"{name}_trajectories"] for name in ("train", "val", "test")]
    if any(not isinstance(values, list) or not values for values in split_values):
        raise ValueError("Train, validation, and test trajectory lists must be nonempty lists")
    if any(any(not isinstance(t, int) or t < 1 for t in values) for values in split_values):
        raise ValueError("Trajectory IDs must be positive integers")
    if any(len(values) != len(set(values)) for values in split_values):
        raise ValueError("A trajectory ID must not be repeated within a split")
    splits = [set(values) for values in split_values]
    if any(not group for group in splits) or any(splits[i] & splits[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Trajectory splits must be nonempty and disjoint")
    if config["num_anchors"] != 8 or config["cwt_scales"] != 64:
        raise ValueError("This implementation expects 8 anchors and 64 CWT scales")
    config["data_dir"] = (path.parent / config["data_dir"]).resolve()
    return config


def set_seed(seed: int) -> None:
    """Seed the data order and model initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ranging_loss(mu: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor, warmup: bool) -> torch.Tensor:
    """Switch from distance MSE to heteroscedastic Gaussian NLL."""
    if warmup:
        return nn.functional.mse_loss(mu, target)
    s = logvar.clamp(-10, 10)
    return (0.5 * torch.exp(-s) * (mu - target).square() + 0.5 * s).mean()


def ranging_epoch(model, loader, device, optimizer=None, warmup=False, clip_norm=1.0):
    """Run one ranging epoch and report errors in centimeters."""
    model.train(optimizer is not None)
    total_loss = total_abs = total_sq = count = 0.0
    for x, distances, _ in loader:
        x, distances = x.to(device), distances.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            mu, logvar = model(x)
            loss = ranging_loss(mu, logvar, distances, warmup)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite ranging loss")
        error = mu.detach() - distances
        total_loss += loss.item() * len(x)
        total_abs += error.abs().sum().item()
        total_sq += error.square().sum().item()
        count += len(x)
    return {"loss": total_loss / count, "mae_cm": 100 * total_abs / (count * 8),
            "rmse_cm": 100 * math.sqrt(total_sq / (count * 8))}


@torch.no_grad()
def graph_data(ranging_model, loader, device):
    """Freeze ranging predictions for the positioning stage."""
    ranging_model.eval()
    distances, sigmas, positions = [], [], []
    for x, _, p in loader:
        mu, logvar = ranging_model(x.to(device))
        distances.append(mu.cpu())
        sigmas.append(torch.exp(0.5 * logvar.clamp(-10, 10)).cpu())
        positions.append(p)
    return TensorDataset(torch.cat(distances), torch.cat(sigmas), torch.cat(positions))


def graph_epoch(model, loader, device, optimizer=None, clip_norm=1.0):
    """Run one positioning epoch with coordinate MSE."""
    model.train(optimizer is not None)
    total_loss = total_error = total_squared_error = count = 0.0
    for d, sigma, position in loader:
        d, sigma, position = d.to(device), sigma.to(device), position.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            prediction = model(d, sigma)
            loss = nn.functional.mse_loss(prediction, position)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                optimizer.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite positioning loss")
        error = (prediction.detach() - position).norm(dim=1)
        total_loss += loss.item() * len(d)
        total_error += error.sum().item()
        total_squared_error += error.square().sum().item()
        count += len(d)
    return {"loss": total_loss / count, "mean_error_cm": 100 * total_error / count,
            "rmse_cm": 100 * math.sqrt(total_squared_error / count)}


def make_loader(dataset, batch_size, shuffle, seed):
    """Construct a deterministic single-process data loader."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "full")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    set_seed(config["seed"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    datasets = {name: TrajectoryDataset(config["data_dir"], config[f"{name}_trajectories"])
                for name in ("train", "val", "test")}
    rconfig = config["ranging"]
    r_epochs = rconfig["epochs"]
    warmup_epochs = rconfig["warmup_epochs"]
    rbatch = rconfig["batch_size"]
    rloaders = {name: make_loader(ds, rbatch, name == "train", config["seed"])
                for name, ds in datasets.items()}
    print(f"Device={device}; split sizes=" + str({name: len(ds) for name, ds in datasets.items()}), flush=True)

    ranging = RangingNet().to(device)
    r_optimizer = torch.optim.AdamW(ranging.parameters(), lr=rconfig["learning_rate"],
                                     weight_decay=rconfig["weight_decay"])
    best_r_mae = float("inf")
    for epoch in range(r_epochs):
        warmup = epoch < warmup_epochs
        train = ranging_epoch(ranging, rloaders["train"], device, r_optimizer, warmup,
                              rconfig["gradient_clip_norm"])
        val = ranging_epoch(ranging, rloaders["val"], device, warmup=warmup)
        print(f"Ranging {epoch + 1}/{r_epochs} {'MSE' if warmup else 'NLL'}: "
              f"train MAE={train['mae_cm']:.2f} cm, val MAE={val['mae_cm']:.2f} cm", flush=True)
        # Require a checkpoint whose uncertainty head has actually been trained.
        if not warmup and val["mae_cm"] < best_r_mae:
            best_r_mae = val["mae_cm"]
            torch.save(ranging.state_dict(), output / "ranging_best.pt")
    if not (output / "ranging_best.pt").is_file():
        raise RuntimeError("No NLL-phase ranging checkpoint; increase epochs")
    ranging.load_state_dict(torch.load(output / "ranging_best.pt", map_location=device, weights_only=True))
    ranging_test = ranging_epoch(ranging, rloaders["test"], device)

    graph_sets = {name: graph_data(ranging, make_loader(ds, rbatch, False, config["seed"]), device)
                  for name, ds in datasets.items()}
    pconfig = config["positioning"]
    graph_loaders = {name: make_loader(ds, pconfig["batch_size"], name == "train", config["seed"])
                     for name, ds in graph_sets.items()}
    graph = DynamicGraphNet(config["led_coords_m"], pconfig["hidden_dim"], pconfig["top_k"]).to(device)
    g_optimizer = torch.optim.Adam(graph.parameters(), lr=pconfig["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        g_optimizer, mode="min", factor=pconfig["scheduler_factor"],
        patience=pconfig["scheduler_patience"])
    graph_epochs = pconfig["epochs"]
    best_p_error = float("inf")
    for epoch in range(graph_epochs):
        train = graph_epoch(graph, graph_loaders["train"], device, g_optimizer,
                            pconfig["gradient_clip_norm"])
        val = graph_epoch(graph, graph_loaders["val"], device)
        scheduler.step(val["loss"])
        print(f"Graph {epoch + 1}/{graph_epochs}: train mean={train['mean_error_cm']:.2f} cm, "
              f"val mean={val['mean_error_cm']:.2f} cm", flush=True)
        if val["mean_error_cm"] < best_p_error:
            best_p_error = val["mean_error_cm"]
            torch.save(graph.state_dict(), output / "graph_best.pt")
    graph.load_state_dict(torch.load(output / "graph_best.pt", map_location=device, weights_only=True))
    graph_test = graph_epoch(graph, graph_loaders["test"], device)
    config_record = json.loads(args.config.resolve().read_text(encoding="utf-8"))
    metrics = {"device": str(device),
               "trajectories": {name: config[f"{name}_trajectories"] for name in datasets},
               "sample_counts": {name: len(ds) for name, ds in datasets.items()},
               "ranging_test": ranging_test, "positioning_test": graph_test,
               "ranging_parameters": sum(p.numel() for p in ranging.parameters()),
               "positioning_parameters": sum(p.numel() for p in graph.parameters()),
               "configuration": config_record}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

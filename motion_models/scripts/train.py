"""Train a two-skill reference predictor and verify the saved policy on held-out data."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from execution_backend.sim.scripts.python_env import use_sonic_python

if __name__ == "__main__":
    use_sonic_python("motion_models.scripts.train")

import torch
from torch.nn import functional as F

from execution_backend.scripts.config import read_yaml_config
from motion_models.scripts.dataset import load_splits
from motion_models.scripts.model import MotionMLP, load_policy
from motion_models.scripts.observations import fit_input_stats, input_layout, normalize_inputs, validate_masks

MODULE_ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def evaluate(model, inputs, targets, mean, scale, batch_size):
    model.eval()
    total = torch.zeros(32, device=inputs.device)
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        prediction = model(batch) * scale + mean
        total += (prediction - targets[start:start + batch_size]).abs().sum(dim=(0, 1))
    per_channel = total / (len(inputs) * targets.shape[1])
    return {"joint_mae_rad": per_channel[:29].mean().item(),
            "pelvis_mae_rad": per_channel[29:].mean().item()}


def train(config, output):
    for key in ("epochs", "batch_size", "history_frames", "history_stride", "sample_stride",
                "horizon_frames", "hidden_units"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    expected_skills = {"wave_greet", "beckon"}
    if set(config["skills"]) != expected_skills or len(config["skills"]) != len(expected_skills):
        raise ValueError("This trainer expects paired recovery v2 data and the wave_greet/beckon commands")
    validate_masks(config)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print("Validating the selection and preparing paired 50 Hz windows ...", flush=True)
    splits, joint_names, counts, manifest_hash = load_splits(config)
    device = torch.device(config["device"])
    x_train, y_train = (tensor.to(device) for tensor in splits["train"])
    x_val, y_val = (tensor.to(device) for tensor in splits["val"])
    x_mean, x_scale = fit_input_stats(x_train, config)
    y_mean = y_train.mean(dim=(0, 1))
    y_scale = y_train.std(dim=(0, 1), unbiased=False).clamp_min(0.03)
    x_train = normalize_inputs(x_train, x_mean, x_scale, config)
    x_val = normalize_inputs(x_val, x_mean, x_scale, config)
    y_train = (y_train - y_mean) / y_scale
    summary = {
        "episodes": {split: dict(modes) for split, modes in counts.items()},
        "windows": {"train": len(x_train), "val": len(x_val)},
        "dataset_manifest_sha256": manifest_hash,
        "target": "sonic_reference", "frequency_hz": 50,
        "hold_current_joint_mae_rad": y_val[:, :, :29].abs().mean().item(),
        "epochs": [],
    }
    print(f"Normal episodes: {summary['episodes']}. Windows: {summary['windows']}. Device: {device}.", flush=True)
    model = MotionMLP(x_train.shape[1], config["hidden_units"], config["horizon_frames"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batch_size = config["batch_size"]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".training-") as temp:
        folder = Path(temp)
        checkpoint = folder / "checkpoint.pt"
        best = float("inf")
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            loss_sum = 0.0
            for indices in torch.randperm(len(x_train), device=device).split(batch_size):
                prediction = model(x_train[indices])
                loss = F.mse_loss(prediction, y_train[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach().item() * len(indices)
            metrics = evaluate(model, x_val, y_val, y_mean, y_scale, batch_size)
            metrics.update(epoch=epoch, train_scaled_mse=loss_sum / len(x_train))
            summary["epochs"].append(metrics)
            print(f"Epoch {epoch}: {metrics}", flush=True)
            if metrics["joint_mae_rad"] < best:
                best = metrics["joint_mae_rad"]
                summary["selected_epoch"] = epoch
                torch.save({
                    "format_version": 1, "weights": model.state_dict(), "config": config,
                    "input_layout": input_layout(joint_names, config),
                    "joint_names": joint_names, "input_mean": x_mean.cpu(), "input_scale": x_scale.cpu(),
                    "target_mean": y_mean.cpu(), "target_scale": y_scale.cpu(),
                    "dataset_manifest_sha256": manifest_hash, "epoch": epoch,
                }, checkpoint)
        restored, state = load_policy(checkpoint)
        verified = evaluate(restored, x_val.cpu(), y_val.cpu(), state["target_mean"], state["target_scale"], batch_size)
        if abs(verified["joint_mae_rad"] - best) > 1e-5:
            raise RuntimeError("Reloaded checkpoint validation differs from the selected epoch")
        summary["reloaded_validation"] = verified
        summary["config"] = config
        (folder / "run.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        final = output / f"wave_beckon_{stamp}"
        folder.rename(final)
    print(f"Saved and verified {final / 'checkpoint.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=MODULE_ROOT / "config/config.yaml")
    parser.add_argument("--output", type=Path, default=MODULE_ROOT / "outputs")
    args = parser.parse_args()
    train(read_yaml_config(args.config), args.output)


if __name__ == "__main__":
    main()

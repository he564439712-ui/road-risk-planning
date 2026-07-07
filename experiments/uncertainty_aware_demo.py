from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset

sys.path.append(str(Path(__file__).resolve().parent))
from risk_aware_astar_single import (  # noqa: E402
    astar_search,
    choose_start_goal,
    largest_connected_road,
    metrics_for,
    plot_path,
    plot_points,
    resolve_paths,
    validate_point,
)


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TinyUNet(nn.Module):
    def __init__(self, base_channels: int = 12) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = DoubleConv(3, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c)
        self.out = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out(d1)


class TensorPatchDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, images: np.ndarray, masks: np.ndarray, augment: bool = True) -> None:
        self.images = images
        self.masks = masks
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        mask = self.masks[index]
        if self.augment:
            if np.random.random() < 0.5:
                image = image[:, :, ::-1]
                mask = mask[:, ::-1]
            if np.random.random() < 0.5:
                image = image[:, ::-1, :]
                mask = mask[::-1, :]
        return torch.from_numpy(image.copy()), torch.from_numpy(mask.copy()).unsqueeze(0)


def load_resized_pair(image_path: Path, mask_path: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    image_arr = np.asarray(image, dtype=np.float32) / 255.0
    mask_arr = (np.asarray(mask) > 127).astype(np.float32)
    image_arr = np.transpose(image_arr, (2, 0, 1))
    return image_arr, mask_arr


def collect_training_patches(
    root: Path,
    train_images: int,
    patches_per_image: int,
    image_size: int,
    patch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image_paths = sorted((root / "tiff" / "train").glob("*.tiff"))[:train_images]
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []

    for image_path in image_paths:
        mask_path = root / "tiff" / "train_labels" / f"{image_path.stem}.tif"
        image, mask = load_resized_pair(image_path, mask_path, image_size)
        road_pixels = np.argwhere(mask > 0.5)
        for patch_index in range(patches_per_image):
            road_centered = patch_index < max(1, patches_per_image // 2) and len(road_pixels) > 0
            if road_centered:
                center = road_pixels[int(rng.integers(len(road_pixels)))]
                row = int(center[0] - patch_size // 2 + rng.integers(-patch_size // 4, patch_size // 4 + 1))
                col = int(center[1] - patch_size // 2 + rng.integers(-patch_size // 4, patch_size // 4 + 1))
            else:
                row = int(rng.integers(0, image_size - patch_size + 1))
                col = int(rng.integers(0, image_size - patch_size + 1))
            row = max(0, min(row, image_size - patch_size))
            col = max(0, min(col, image_size - patch_size))
            images.append(image[:, row : row + patch_size, col : col + patch_size])
            masks.append(mask[row : row + patch_size, col : col + patch_size])

    if not images:
        raise ValueError("no training patches were collected")
    return np.stack(images).astype(np.float32), np.stack(masks).astype(np.float32)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    numerator = 2.0 * torch.sum(probs * targets, dim=(1, 2, 3)) + epsilon
    denominator = torch.sum(probs + targets, dim=(1, 2, 3)) + epsilon
    return 1.0 - torch.mean(numerator / denominator)


def train_model(
    model: nn.Module,
    images: np.ndarray,
    masks: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_pos_weight: float,
    output_dir: Path,
) -> list[dict[str, float]]:
    dataset = TensorPatchDataset(images, masks, augment=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    positive_ratio = float(np.mean(masks))
    pos_weight_value = min(max_pos_weight, max(1.0, (1.0 - positive_ratio) / max(positive_ratio, 1e-4)))
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    logs: list[dict[str, float]] = []

    model.train()
    for epoch in range(1, epochs + 1):
        started_at = time.perf_counter()
        total_loss = 0.0
        total_bce = 0.0
        total_dice = 0.0
        for batch_images, batch_masks in loader:
            optimizer.zero_grad()
            logits = model(batch_images)
            bce = F.binary_cross_entropy_with_logits(logits, batch_masks, pos_weight=pos_weight)
            d_loss = dice_loss(logits, batch_masks)
            loss = bce + d_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_images)
            total_bce += float(bce.item()) * len(batch_images)
            total_dice += float(d_loss.item()) * len(batch_images)

        count = len(dataset)
        row = {
            "epoch": float(epoch),
            "loss": total_loss / count,
            "bce": total_bce / count,
            "dice_loss": total_dice / count,
            "seconds": time.perf_counter() - started_at,
            "positive_ratio": positive_ratio,
            "pos_weight": pos_weight_value,
        }
        logs.append(row)
        print(
            f"epoch={epoch} loss={row['loss']:.4f} bce={row['bce']:.4f} "
            f"dice_loss={row['dice_loss']:.4f} seconds={row['seconds']:.1f}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(logs[0].keys()))
        writer.writeheader()
        writer.writerows(logs)
    torch.save(model.state_dict(), output_dir / "tiny_unet.pt")
    return logs


@torch.no_grad()
def predict_probability(model: nn.Module, image: np.ndarray) -> np.ndarray:
    model.eval()
    batch = torch.from_numpy(np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0)
    logits = model(batch)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    return prob.astype(np.float32)


def normalized_entropy(probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return (-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / math.log(2.0)).astype(np.float32)


def normalize_finite(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(values, dtype=np.float32)
    selected = values[mask]
    if selected.size == 0:
        return normalized
    low = float(np.min(selected))
    high = float(np.max(selected))
    if high > low:
        normalized[mask] = (selected - low) / (high - low)
    return normalized


def build_uncertainty_risk_map(
    probability: np.ndarray,
    traversable: np.ndarray,
    probability_weight: float,
    uncertainty_weight: float,
    boundary_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    distance = ndimage.distance_transform_edt(traversable).astype(np.float32)
    uncertainty = normalized_entropy(probability)
    boundary_raw = np.zeros_like(probability, dtype=np.float32)
    boundary_raw[traversable] = 1.0 / (distance[traversable] + 1e-3)
    boundary = normalize_finite(boundary_raw, traversable)
    probability_risk = 1.0 - probability
    total_weight = probability_weight + uncertainty_weight + boundary_weight
    combined = (
        probability_weight * probability_risk
        + uncertainty_weight * uncertainty
        + boundary_weight * boundary
    ) / max(total_weight, 1e-6)
    risk = np.full(probability.shape, np.inf, dtype=np.float32)
    risk[traversable] = 10.0 * combined[traversable]
    return risk, uncertainty, boundary, distance


def segmentation_metrics(probability: np.ndarray, ground_truth: np.ndarray, threshold: float) -> dict[str, float]:
    pred = probability >= threshold
    gt = ground_truth.astype(bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    iou = tp / max(tp + fp + fn, 1.0)
    dice = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
    return {"iou": iou, "dice": dice, "precision": precision, "recall": recall}


def save_metrics_csv(rows: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_gray_image(values: np.ndarray, output_path: Path) -> None:
    arr = np.clip(values, 0.0, 1.0)
    Image.fromarray((arr * 255).astype(np.uint8)).save(output_path)


def save_uncertainty_figure(
    image: np.ndarray,
    ground_truth: np.ndarray,
    probability: np.ndarray,
    uncertainty: np.ndarray,
    risk: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    astar_path: list[tuple[int, int]],
    proposed_path: list[tuple[int, int]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    risk_cmap = plt.cm.magma.copy()
    risk_cmap.set_bad("black")
    visible_risk = np.where(np.isfinite(risk), risk, np.nan)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.ravel()

    panels = [
        ("(a) Image", image, None, None, None),
        ("(b) Ground-truth mask", ground_truth, "gray", None, None),
        ("(c) Predicted road probability", probability, "viridis", 0, 1),
        ("(d) Prediction uncertainty", uncertainty, "inferno", 0, 1),
        ("(e) Uncertainty-aware risk map", visible_risk, risk_cmap, 0, 10),
    ]
    for ax, (title, data, cmap, vmin, vmax) in zip(axes[:5], panels):
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
        plot_points(ax, start, goal)

    axes[5].imshow(image)
    axes[5].set_title("(f) Path comparison")
    axes[5].axis("off")
    plot_path(axes[5], astar_path, "#ff7f0e", "A*", 1.8)
    plot_path(axes[5], proposed_path, "#17becf", "Uncertainty-aware A*", 1.8)
    plot_points(axes[5], start, goal)
    axes[5].legend(loc="lower right", frameon=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def write_summary(
    output_path: Path,
    args: argparse.Namespace,
    segmentation: dict[str, float],
    planning_rows: list[dict[str, float | int | str]],
    start: tuple[int, int],
    goal: tuple[int, int],
    traversability_mode: str,
) -> None:
    lines = [
        "# Uncertainty-Aware Demo Summary",
        "",
        f"- image: `{args.split}/{args.image_id}`",
        f"- image_size: `{args.image_size}`",
        f"- traversability: `{traversability_mode}`",
        f"- start: `{start[0]},{start[1]}`",
        f"- goal: `{goal[0]},{goal[1]}`",
        "",
        "## Segmentation Metrics",
        "",
    ]
    if args.skip_train:
        lines.insert(5, f"- checkpoint: `{args.checkpoint}`")
        lines.insert(6, "- training: `skipped`")
    else:
        lines.insert(5, f"- training_images: `{args.train_images}`")
        lines.insert(6, f"- patches_per_image: `{args.patches_per_image}`")
        lines.insert(7, f"- epochs: `{args.epochs}`")
    for key, value in segmentation.items():
        lines.append(f"- {key}: `{value:.4f}`")
    lines.extend(["", "## Planning Metrics", ""])
    for row in planning_rows:
        lines.append(
            f"- {row['method']}: length `{float(row['path_length']):.2f}`, "
            f"avg risk `{float(row['average_risk']):.4f}`, "
            f"time `{float(row['planning_time_ms']):.2f} ms`, "
            f"expanded `{row['expanded_nodes']}`"
        )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quick U-Net probability + uncertainty-aware path planning demo.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--image-id", default="24478825_15")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--train-images", type=int, default=12)
    parser.add_argument("--patches-per-image", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-channels", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-pos-weight", type=float, default=8.0)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--risk-weight", type=float, default=6.0)
    parser.add_argument("--probability-weight", type=float, default=0.4)
    parser.add_argument("--uncertainty-weight", type=float, default=0.3)
    parser.add_argument("--boundary-weight", type=float, default=0.3)
    parser.add_argument("--traversability", choices=["gt", "pred"], default="gt")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "uncertainty_demo")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output_dir = args.root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model = TinyUNet(base_channels=args.base_channels)
    if args.skip_train:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --skip-train is used")
        checkpoint_path = args.root / args.checkpoint if not args.checkpoint.is_absolute() else args.checkpoint
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"loaded checkpoint={checkpoint_path}")
    else:
        print("collecting training patches...")
        train_images, train_masks = collect_training_patches(
            root=args.root,
            train_images=args.train_images,
            patches_per_image=args.patches_per_image,
            image_size=args.image_size,
            patch_size=args.patch_size,
            seed=args.seed,
        )
        print(f"patches={len(train_images)} road_pixel_ratio={float(np.mean(train_masks)):.4f}")
        train_model(
            model=model,
            images=train_images,
            masks=train_masks,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            max_pos_weight=args.max_pos_weight,
            output_dir=output_dir,
        )

    image_path, mask_path = resolve_paths(args.root, args.split, args.image_id)
    image = Image.open(image_path).convert("RGB").resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
    ground_truth = Image.open(mask_path).convert("L").resize((args.image_size, args.image_size), Image.Resampling.NEAREST)
    image_arr = np.asarray(image)
    gt_mask = np.asarray(ground_truth) > 127

    probability = predict_probability(model, image_arr)
    segmentation = segmentation_metrics(probability, gt_mask, args.threshold)
    print(
        "segmentation "
        + " ".join(f"{key}={value:.4f}" for key, value in segmentation.items())
    )

    pred_mask = probability >= args.threshold
    if args.traversability == "pred" and np.any(pred_mask):
        traversable = largest_connected_road(pred_mask)
        traversability_mode = "predicted mask"
    else:
        traversable = largest_connected_road(gt_mask)
        traversability_mode = "ground-truth mask"

    risk, uncertainty, boundary, distance = build_uncertainty_risk_map(
        probability=probability,
        traversable=traversable,
        probability_weight=args.probability_weight,
        uncertainty_weight=args.uncertainty_weight,
        boundary_weight=args.boundary_weight,
    )
    start, goal = choose_start_goal(traversable, distance, args.seed)
    validate_point("start", start, traversable)
    validate_point("goal", goal, traversable)

    baseline = astar_search(
        name="A*",
        traversable=traversable,
        risk=risk,
        start=start,
        goal=goal,
        heuristic_weight=1.0,
        risk_weight=0.0,
    )
    proposed = astar_search(
        name="Uncertainty-Aware A*",
        traversable=traversable,
        risk=risk,
        start=start,
        goal=goal,
        heuristic_weight=1.0,
        risk_weight=args.risk_weight,
    )
    planning_rows = [metrics_for(baseline, risk, distance), metrics_for(proposed, risk, distance)]
    save_metrics_csv(planning_rows, output_dir / "planning_metrics.csv")
    save_metrics_csv([segmentation], output_dir / "segmentation_metrics.csv")

    save_gray_image(probability, output_dir / "probability.png")
    save_gray_image(uncertainty, output_dir / "uncertainty.png")
    save_gray_image(boundary, output_dir / "boundary_risk.png")
    Image.fromarray((gt_mask.astype(np.uint8) * 255)).save(output_dir / "ground_truth_mask.png")
    Image.fromarray((pred_mask.astype(np.uint8) * 255)).save(output_dir / "predicted_mask.png")
    save_uncertainty_figure(
        image=image_arr,
        ground_truth=gt_mask,
        probability=probability,
        uncertainty=uncertainty,
        risk=risk,
        start=start,
        goal=goal,
        astar_path=baseline.path,
        proposed_path=proposed.path,
        output_path=output_dir / "uncertainty_path_demo.png",
    )
    write_summary(
        output_path=output_dir / "summary.md",
        args=args,
        segmentation=segmentation,
        planning_rows=planning_rows,
        start=start,
        goal=goal,
        traversability_mode=traversability_mode,
    )

    print(f"image={args.split}/{args.image_id}")
    print(f"traversability={traversability_mode}")
    print(f"start={start[0]},{start[1]} goal={goal[0]},{goal[1]}")
    print(f"output_dir={output_dir}")
    for row in planning_rows:
        print(
            f"{row['method']}: success={row['success']} length={float(row['path_length']):.2f} "
            f"avg_risk={float(row['average_risk']):.4f} time_ms={float(row['planning_time_ms']):.2f}"
        )


if __name__ == "__main__":
    main()

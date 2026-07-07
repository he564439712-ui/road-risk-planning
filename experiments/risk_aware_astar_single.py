from __future__ import annotations

import argparse
import csv
import heapq
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage


Point = tuple[int, int]  # row, col


NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
)


@dataclass(frozen=True)
class SearchResult:
    name: str
    path: list[Point]
    planning_time_ms: float
    expanded_nodes: int
    success: bool


def parse_point(value: str) -> Point:
    try:
        row_text, col_text = value.split(",", maxsplit=1)
        return int(row_text), int(col_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("point must use row,col format") from exc


def resolve_paths(root: Path, split: str, image_id: str) -> tuple[Path, Path]:
    image_path = root / "tiff" / split / f"{image_id}.tiff"
    mask_path = root / "tiff" / f"{split}_labels" / f"{image_id}.tif"
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"mask not found: {mask_path}")
    return image_path, mask_path


def load_and_resize(image_path: Path, mask_path: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    mask = mask.resize((size, size), Image.Resampling.NEAREST)
    image_arr = np.asarray(image)
    road_mask = np.asarray(mask) > 127
    return image_arr, road_mask


def largest_connected_road(road_mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(road_mask, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        raise ValueError("road mask contains no traversable pixels")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def build_risk_map(road_mask: np.ndarray, epsilon: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    distance = ndimage.distance_transform_edt(road_mask).astype(np.float32)
    risk = np.full(road_mask.shape, np.inf, dtype=np.float32)
    inv_distance = 1.0 / (distance[road_mask] + epsilon)
    low = float(inv_distance.min())
    high = float(inv_distance.max())
    if high > low:
        risk[road_mask] = 10.0 * (inv_distance - low) / (high - low)
    else:
        risk[road_mask] = 0.0
    return risk, distance


def choose_start_goal(road_component: np.ndarray, distance: np.ndarray, seed: int) -> tuple[Point, Point]:
    rng = np.random.default_rng(seed)
    max_distance = float(np.max(distance[road_component]))
    center_threshold = max(1.5, 0.65 * max_distance)
    candidates = np.argwhere(road_component & (distance >= center_threshold))
    if len(candidates) < 2:
        center_threshold = max(1.0, float(np.percentile(distance[road_component], 80)))
        candidates = np.argwhere(road_component & (distance >= center_threshold))
    if len(candidates) < 2:
        candidates = np.argwhere(road_component)
    if len(candidates) < 2:
        raise ValueError("not enough traversable pixels to select start and goal")

    sample_size = min(5000, len(candidates))
    sample = candidates[rng.choice(len(candidates), size=sample_size, replace=False)]
    first = sample[int(rng.integers(sample_size))]
    second = sample[np.argmax(np.sum((sample - first) ** 2, axis=1))]
    third = sample[np.argmax(np.sum((sample - second) ** 2, axis=1))]
    return (int(second[0]), int(second[1])), (int(third[0]), int(third[1]))


def validate_point(name: str, point: Point, road_component: np.ndarray) -> None:
    rows, cols = road_component.shape
    row, col = point
    if row < 0 or row >= rows or col < 0 or col >= cols:
        raise ValueError(f"{name} {point} is outside the map")
    if not road_component[row, col]:
        raise ValueError(f"{name} {point} is not inside the selected connected road region")


def heuristic(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def iter_neighbors(point: Point, traversable: np.ndarray) -> Iterable[tuple[Point, float]]:
    row, col = point
    rows, cols = traversable.shape
    for dr, dc, step_cost in NEIGHBORS_8:
        nr = row + dr
        nc = col + dc
        if 0 <= nr < rows and 0 <= nc < cols and traversable[nr, nc]:
            yield (nr, nc), step_cost


def reconstruct_path(came_from: dict[Point, Point], current: Point) -> list[Point]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar_search(
    name: str,
    traversable: np.ndarray,
    risk: np.ndarray,
    start: Point,
    goal: Point,
    heuristic_weight: float = 1.0,
    risk_weight: float = 0.0,
) -> SearchResult:
    started_at = time.perf_counter()
    frontier: list[tuple[float, int, Point]] = []
    heapq.heappush(frontier, (0.0, 0, start))
    came_from: dict[Point, Point] = {}
    cost_so_far: dict[Point, float] = {start: 0.0}
    expanded_nodes = 0
    counter = 1

    while frontier:
        _, _, current = heapq.heappop(frontier)
        expanded_nodes += 1
        if current == goal:
            elapsed = (time.perf_counter() - started_at) * 1000.0
            return SearchResult(name, reconstruct_path(came_from, current), elapsed, expanded_nodes, True)

        for neighbor, step_cost in iter_neighbors(current, traversable):
            risk_cost = risk_weight * float(risk[neighbor]) / 10.0
            new_cost = cost_so_far[current] + step_cost + risk_cost
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                priority = new_cost + heuristic_weight * heuristic(neighbor, goal)
                heapq.heappush(frontier, (priority, counter, neighbor))
                counter += 1
                came_from[neighbor] = current

    elapsed = (time.perf_counter() - started_at) * 1000.0
    return SearchResult(name, [], elapsed, expanded_nodes, False)


def path_length(path: list[Point]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        total += math.hypot(r2 - r1, c2 - c1)
    return total


def turn_count(path: list[Point]) -> int:
    if len(path) < 3:
        return 0
    turns = 0
    prev_dir = (path[1][0] - path[0][0], path[1][1] - path[0][1])
    for a, b in zip(path[1:], path[2:]):
        direction = (b[0] - a[0], b[1] - a[1])
        if direction != prev_dir:
            turns += 1
        prev_dir = direction
    return turns


def metrics_for(result: SearchResult, risk: np.ndarray, distance: np.ndarray) -> dict[str, float | int | str]:
    if not result.success:
        return {
            "method": result.name,
            "success": 0,
            "path_length": math.nan,
            "planning_time_ms": result.planning_time_ms,
            "expanded_nodes": result.expanded_nodes,
            "average_risk": math.nan,
            "maximum_risk": math.nan,
            "minimum_distance_to_boundary": math.nan,
            "turns": math.nan,
        }

    rows = np.array([p[0] for p in result.path], dtype=np.int32)
    cols = np.array([p[1] for p in result.path], dtype=np.int32)
    path_risk = risk[rows, cols]
    path_distance = distance[rows, cols]
    return {
        "method": result.name,
        "success": 1,
        "path_length": path_length(result.path),
        "planning_time_ms": result.planning_time_ms,
        "expanded_nodes": result.expanded_nodes,
        "average_risk": float(np.mean(path_risk)),
        "maximum_risk": float(np.max(path_risk)),
        "minimum_distance_to_boundary": float(np.min(path_distance)),
        "turns": turn_count(result.path),
    }


def save_metrics(metrics: list[dict[str, float | int | str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "success",
        "path_length",
        "planning_time_ms",
        "expanded_nodes",
        "average_risk",
        "maximum_risk",
        "minimum_distance_to_boundary",
        "turns",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


def save_risk_map(risk: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visible_risk = np.where(np.isfinite(risk), risk, np.nan)
    cmap = plt.cm.magma.copy()
    cmap.set_bad("black")
    plt.figure(figsize=(6, 6))
    plt.imshow(visible_risk, cmap=cmap, vmin=0, vmax=10)
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04, label="Risk")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_path(ax: plt.Axes, path: list[Point], color: str, label: str, linewidth: float = 2.0) -> None:
    if not path:
        return
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    ax.plot(cols, rows, color=color, linewidth=linewidth, label=label)


def plot_points(ax: plt.Axes, start: Point, goal: Point) -> None:
    ax.scatter([start[1]], [start[0]], c="#2ca02c", s=36, marker="o", edgecolors="white", linewidths=0.8)
    ax.scatter([goal[1]], [goal[0]], c="#d62728", s=42, marker="*", edgecolors="white", linewidths=0.8)


def save_comparison_figure(
    image: np.ndarray,
    road_mask: np.ndarray,
    risk: np.ndarray,
    start: Point,
    goal: Point,
    astar_result: SearchResult,
    risk_result: SearchResult,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visible_risk = np.where(np.isfinite(risk), risk, np.nan)
    risk_cmap = plt.cm.magma.copy()
    risk_cmap.set_bad("black")
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.ravel()

    panels = [
        ("(a) Original image", image, None),
        ("(b) Road mask", road_mask, "gray"),
        ("(c) Risk grid map", visible_risk, risk_cmap),
    ]
    for ax, (title, arr, cmap) in zip(axes[:3], panels):
        ax.imshow(arr, cmap=cmap, vmin=0 if title.startswith("(c)") else None, vmax=10 if title.startswith("(c)") else None)
        ax.set_title(title)
        ax.axis("off")
        plot_points(ax, start, goal)

    axes[3].imshow(image)
    axes[3].set_title("(d) A* path")
    axes[3].axis("off")
    plot_path(axes[3], astar_result.path, "#ff7f0e", "A*", 2.2)
    plot_points(axes[3], start, goal)

    axes[4].imshow(image)
    axes[4].set_title("(e) Risk-Aware A* path")
    axes[4].axis("off")
    plot_path(axes[4], risk_result.path, "#17becf", "Risk-Aware A*", 2.2)
    plot_points(axes[4], start, goal)

    axes[5].imshow(image)
    axes[5].set_title("(f) Path comparison")
    axes[5].axis("off")
    plot_path(axes[5], astar_result.path, "#ff7f0e", "A*", 1.8)
    plot_path(axes[5], risk_result.path, "#17becf", "Risk-Aware A*", 1.8)
    plot_points(axes[5], start, goal)
    axes[5].legend(loc="lower right", frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close(fig)


def save_preprocessed_images(
    image: np.ndarray,
    road_mask: np.ndarray,
    road_component: np.ndarray,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_dir / "original_512.png")
    Image.fromarray((road_mask.astype(np.uint8) * 255)).save(output_dir / "mask_512.png")
    Image.fromarray((road_component.astype(np.uint8) * 255)).save(output_dir / "traversable_component_512.png")


def print_metrics(metrics: list[dict[str, float | int | str]]) -> None:
    headers = [
        "method",
        "success",
        "path_length",
        "planning_time_ms",
        "expanded_nodes",
        "average_risk",
        "maximum_risk",
        "minimum_distance_to_boundary",
        "turns",
    ]
    print(",".join(headers))
    for row in metrics:
        values = []
        for key in headers:
            value = row[key]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        print(",".join(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run single-image A* vs Risk-Aware A* on road masks.")
    parser.add_argument("--root", type=Path, default=Path("."), help="dataset/project root")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="dataset split")
    parser.add_argument("--image-id", default="24478825_15", help="image id without extension")
    parser.add_argument("--size", type=int, default=512, help="square resize size")
    parser.add_argument("--risk-weight", type=float, default=4.0, help="beta weight for normalized risk cost")
    parser.add_argument("--seed", type=int, default=7, help="seed for automatic start/goal selection")
    parser.add_argument("--start", type=parse_point, default=None, help="manual start in row,col format")
    parser.add_argument("--goal", type=parse_point, default=None, help="manual goal in row,col format")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "single_case", help="output directory")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_path, mask_path = resolve_paths(args.root, args.split, args.image_id)
    image, road_mask = load_and_resize(image_path, mask_path, args.size)
    road_component = largest_connected_road(road_mask)
    risk, distance = build_risk_map(road_component)

    if args.start is None or args.goal is None:
        start, goal = choose_start_goal(road_component, distance, args.seed)
    else:
        start, goal = args.start, args.goal
    validate_point("start", start, road_component)
    validate_point("goal", goal, road_component)

    astar_result = astar_search(
        name="A*",
        traversable=road_component,
        risk=risk,
        start=start,
        goal=goal,
        heuristic_weight=1.0,
        risk_weight=0.0,
    )
    risk_result = astar_search(
        name="Risk-Aware A*",
        traversable=road_component,
        risk=risk,
        start=start,
        goal=goal,
        heuristic_weight=1.0,
        risk_weight=args.risk_weight,
    )

    output_dir = args.root / args.output_dir
    save_preprocessed_images(image, road_mask, road_component, output_dir)
    save_risk_map(risk, output_dir / "risk_map.png")
    save_comparison_figure(
        image=image,
        road_mask=road_mask,
        risk=risk,
        start=start,
        goal=goal,
        astar_result=astar_result,
        risk_result=risk_result,
        output_path=output_dir / "path_comparison.png",
    )
    metrics = [metrics_for(astar_result, risk, distance), metrics_for(risk_result, risk, distance)]
    save_metrics(metrics, output_dir / "metrics.csv")

    print(f"image={args.split}/{args.image_id}")
    print(f"start={start[0]},{start[1]} goal={goal[0]},{goal[1]}")
    print(f"output_dir={output_dir}")
    print_metrics(metrics)


if __name__ == "__main__":
    main()

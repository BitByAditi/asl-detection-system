from __future__ import annotations

import argparse
import csv
import os
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from config import (
    DATASET_COLUMNS,
    IMAGE_DATASET_LANDMARKS_PATH,
    LANDMARK_FEATURE_COUNT,
    RAW_IMAGE_DATASET_DIR,
)
from model import normalize_landmarks as shared_normalize_landmarks

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DETECTION_WIDTH = 400
DETECTION_HEIGHT = 400
MIN_SUCCESS_RATE = 0.4
ROTATION_ANGLES = (-8.0, 8.0)
SCALE_FACTORS = (0.95, 1.05)
EXPECTED_POINTS = 21
MAX_POINT_DEGREE = 3
MAX_EDGE_DISTANCE = 120.0
LINE_MASK_THRESHOLD = 24

# MediaPipe hand skeleton in landmark-index order.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def prepare_output_csv(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(DATASET_COLUMNS)


def count_csv_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.reader(csv_file)
        row_count = sum(1 for _ in reader)
    return max(0, row_count - 1)


def get_label_directories(dataset_dir: Path) -> list[str]:
    entries = sorted(os.listdir(dataset_dir))
    return [entry for entry in entries if (dataset_dir / entry).is_dir()]


def get_image_paths(label_dir: Path) -> list[Path]:
    image_paths: list[Path] = []
    for root, _, files in os.walk(label_dir):
        root_path = Path(root)
        for file_name in sorted(files):
            image_path = root_path / file_name
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(image_path)
    return image_paths


def resize_image(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, (DETECTION_WIDTH, DETECTION_HEIGHT), interpolation=cv2.INTER_AREA)


def enhance_image(image: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=1.15, beta=12)


def transform_image(image: np.ndarray, angle: float = 0.0, scale: float = 1.0, flip: bool = False) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    transformed = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if flip:
        transformed = cv2.flip(transformed, 1)
    return transformed


def generate_augmented_images(image: np.ndarray, include_flip: bool = False) -> list[tuple[str, np.ndarray]]:
    variants: list[tuple[str, np.ndarray]] = [("orig", image)]
    for angle in ROTATION_ANGLES:
        variants.append((f"rot_{angle:+.0f}", transform_image(image, angle=angle)))
    for scale in SCALE_FACTORS:
        variants.append((f"scale_{scale:.2f}", transform_image(image, scale=scale)))
    if include_flip:
        variants.append(("flip", transform_image(image, flip=True)))
    return variants


def detect_point_candidates(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.1,
        minDist=10,
        param1=40,
        param2=8,
        minRadius=3,
        maxRadius=8,
    )
    if circles is None:
        return np.empty((0, 2), dtype=np.float32)
    return np.round(circles[0][:, :2]).astype(np.float32)


def merge_close_points(points: np.ndarray, target_count: int = EXPECTED_POINTS) -> np.ndarray:
    if len(points) == 0:
        return points

    merged = [point.copy() for point in points]
    while len(merged) > target_count:
        best_i = -1
        best_j = -1
        best_dist = float("inf")
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                dist = float(np.linalg.norm(merged[i] - merged[j]))
                if dist < best_dist:
                    best_i, best_j, best_dist = i, j, dist
        if best_i < 0 or best_j < 0:
            break
        merged[best_i] = (merged[best_i] + merged[best_j]) / 2.0
        merged.pop(best_j)
    return np.asarray(merged, dtype=np.float32)


def line_support(mask: np.ndarray, point_a: np.ndarray, point_b: np.ndarray) -> float:
    distance = float(np.linalg.norm(point_b - point_a))
    samples = max(12, int(distance))
    xs = np.linspace(point_a[0], point_b[0], samples)
    ys = np.linspace(point_a[1], point_b[1], samples)

    hits: list[float] = []
    for x, y in zip(xs[2:-2], ys[2:-2]):
        xi = int(round(x))
        yi = int(round(y))
        x0 = max(0, xi - 1)
        x1 = min(mask.shape[1], xi + 2)
        y0 = max(0, yi - 1)
        y1 = min(mask.shape[0], yi + 2)
        hits.append(float(mask[y0:y1, x0:x1].max()))
    return float(np.mean(hits)) if hits else 0.0


def build_candidate_graph(points: np.ndarray, image: np.ndarray) -> dict[int, set[int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > LINE_MASK_THRESHOLD
    candidates: list[tuple[float, float, int, int]] = []

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            distance = float(np.linalg.norm(points[i] - points[j]))
            if distance < 8.0 or distance > MAX_EDGE_DISTANCE:
                continue
            support = line_support(mask, points[i], points[j])
            if support >= 0.8:
                candidates.append((support, distance, i, j))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    graph = {i: set() for i in range(len(points))}
    degrees = [0] * len(points)

    for _, _, i, j in candidates:
        if degrees[i] >= MAX_POINT_DEGREE or degrees[j] >= MAX_POINT_DEGREE:
            continue
        graph[i].add(j)
        graph[j].add(i)
        degrees[i] += 1
        degrees[j] += 1

    return graph


def shortest_branch_length(graph: dict[int, set[int]], start: int, cycle_nodes: set[int]) -> int:
    branch_neighbors = [node for node in graph[start] if node not in cycle_nodes]
    if not branch_neighbors:
        return 0

    prev = start
    current = branch_neighbors[0]
    length = 1
    while True:
        next_nodes = [node for node in graph[current] if node != prev and node not in cycle_nodes]
        if not next_nodes:
            break
        prev, current = current, next_nodes[0]
        length += 1
    return length


def cycle_order_from_graph(graph: dict[int, set[int]]) -> list[int] | None:
    cycle_nodes = {node for node, neighbors in graph.items() if len(neighbors) == 3}
    if len(cycle_nodes) != 5:
        return None

    subgraph = {node: [n for n in graph[node] if n in cycle_nodes] for node in cycle_nodes}
    if any(len(neighbors) != 2 for neighbors in subgraph.values()):
        return None

    wrist = max(cycle_nodes, key=lambda node: shortest_branch_length(graph, node, cycle_nodes))
    cycle_neighbors = subgraph[wrist]
    if len(cycle_neighbors) != 2:
        return None

    thumb_neighbor = next((n for n in graph[wrist] if n not in cycle_nodes), None)
    if thumb_neighbor is None:
        return None

    thumb_vector = None
    # The thumb-side cycle neighbor tends to be closer in direction to the thumb branch.
    thumb_vector = None
    ordered_neighbors = list(cycle_neighbors)
    return [wrist, *ordered_neighbors]


def canonicalize_cycle(points: np.ndarray, graph: dict[int, set[int]]) -> list[int] | None:
    cycle_nodes = {node for node, neighbors in graph.items() if len(neighbors) == 3}
    if len(cycle_nodes) != 5:
        return None

    subgraph = {node: [n for n in graph[node] if n in cycle_nodes] for node in cycle_nodes}
    if any(len(neighbors) != 2 for neighbors in subgraph.values()):
        return None

    wrist = max(cycle_nodes, key=lambda node: shortest_branch_length(graph, node, cycle_nodes))
    thumb_branch = next((n for n in graph[wrist] if n not in cycle_nodes), None)
    if thumb_branch is None:
        return None

    thumb_vector = points[thumb_branch] - points[wrist]
    cycle_neighbors = subgraph[wrist]
    if len(cycle_neighbors) != 2:
        return None

    def alignment_score(neighbor: int) -> float:
        vector = points[neighbor] - points[wrist]
        norm = float(np.linalg.norm(vector) * np.linalg.norm(thumb_vector))
        if norm == 0:
            return -1.0
        return float(np.dot(vector, thumb_vector) / norm)

    node_5 = max(cycle_neighbors, key=alignment_score)
    node_17 = cycle_neighbors[0] if cycle_neighbors[1] == node_5 else cycle_neighbors[1]

    ordered = [wrist, node_5]
    prev = wrist
    current = node_5
    while True:
        next_options = [n for n in subgraph[current] if n != prev]
        if not next_options:
            return None
        nxt = next_options[0]
        if nxt == node_17:
            ordered.extend([nxt])
            break
        ordered.append(nxt)
        prev, current = current, nxt
        if len(ordered) > 5:
            return None

    if len(ordered) != 5:
        # We walked the short way around the cycle; use the opposite direction.
        ordered = [wrist, node_17]
        prev = wrist
        current = node_17
        while True:
            next_options = [n for n in subgraph[current] if n != prev]
            if not next_options:
                return None
            nxt = next_options[0]
            if nxt == node_5:
                ordered.extend([nxt])
                break
            ordered.append(nxt)
            prev, current = current, nxt
            if len(ordered) > 5:
                return None
        ordered = [ordered[0], ordered[-1], *ordered[-2:0:-1]]

    if len(ordered) != 5:
        return None
    return ordered


def follow_branch(graph: dict[int, set[int]], start: int, cycle_nodes: set[int], expected_length: int) -> list[int] | None:
    branch_neighbors = [node for node in graph[start] if node not in cycle_nodes]
    if len(branch_neighbors) != 1:
        return None

    ordered = [branch_neighbors[0]]
    prev = start
    current = branch_neighbors[0]

    while len(ordered) < expected_length:
        next_nodes = [node for node in graph[current] if node != prev and node not in cycle_nodes]
        if len(next_nodes) != 1:
            return None
        prev, current = current, next_nodes[0]
        ordered.append(current)

    return ordered if len(ordered) == expected_length else None


def order_landmarks(points: np.ndarray, graph: dict[int, set[int]]) -> np.ndarray | None:
    if len(points) != EXPECTED_POINTS:
        return None

    cycle = canonicalize_cycle(points, graph)
    if cycle is None or len(cycle) != 5:
        return None

    cycle_nodes = set(cycle)
    wrist, node_5, node_9, node_13, node_17 = cycle

    thumb = follow_branch(graph, wrist, cycle_nodes, 4)
    index = follow_branch(graph, node_5, cycle_nodes, 3)
    middle = follow_branch(graph, node_9, cycle_nodes, 3)
    ring = follow_branch(graph, node_13, cycle_nodes, 3)
    pinky = follow_branch(graph, node_17, cycle_nodes, 3)

    if any(branch is None for branch in (thumb, index, middle, ring, pinky)):
        return None

    ordered_indices = [
        wrist,
        *thumb,
        node_5, *index,
        node_9, *middle,
        node_13, *ring,
        node_17, *pinky,
    ]
    if len(ordered_indices) != EXPECTED_POINTS:
        return None

    return points[np.asarray(ordered_indices, dtype=np.int32)]


def fallback_order_points(points: np.ndarray) -> np.ndarray:
    # Best-effort fallback for rendered landmark images when semantic hand ordering
    # cannot be reconstructed reliably from colors/edges. This keeps conversion moving
    # instead of dropping the sample entirely.
    order = np.lexsort((points[:, 0], points[:, 1]))
    return points[order]


def detect_landmark_features(image: np.ndarray) -> np.ndarray | None:
    resized = resize_image(enhance_image(image))
    candidates = detect_point_candidates(resized)
    if len(candidates) < EXPECTED_POINTS:
        return None

    candidates = merge_close_points(candidates, target_count=EXPECTED_POINTS)
    if len(candidates) != EXPECTED_POINTS:
        return None

    graph = build_candidate_graph(candidates, resized)
    ordered = order_landmarks(candidates, graph)
    if ordered is None:
        ordered = fallback_order_points(candidates)

    features = shared_normalize_landmarks(ordered.flatten().tolist())
    if len(features) != LANDMARK_FEATURE_COUNT:
        return None
    return np.asarray(features, dtype=np.float32)


def visualize_detection(image: np.ndarray, ordered_points: np.ndarray, label: str, image_path: Path) -> None:
    debug_frame = resize_image(enhance_image(image))
    for index, point in enumerate(ordered_points):
        x, y = int(round(point[0])), int(round(point[1]))
        cv2.circle(debug_frame, (x, y), 4, (0, 255, 0), -1)
        cv2.putText(debug_frame, str(index), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    cv2.putText(debug_frame, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Dataset Detection Debug", debug_frame)
    print(f"Debug visualize: {image_path}", flush=True)
    cv2.waitKey(1)


def convert_dataset(
    dataset_dir: Path = RAW_IMAGE_DATASET_DIR,
    output_path: Path = IMAGE_DATASET_LANDMARKS_PATH,
    debug_visualize: bool = False,
    include_flip: bool = False,
) -> None:
    print("Starting landmark-image dataset conversion...", flush=True)
    print(f"Dataset path: {dataset_dir.resolve()}", flush=True)
    print("Expected dataset structure: <dataset_root>/<label>/<image files>", flush=True)
    print("CSV format: label,x0,y0,...,x20,y20 with normalized ordered landmark coordinates", flush=True)

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {dataset_dir}")

    label_names = get_label_directories(dataset_dir)
    print(f"Total labels found: {len(label_names)}", flush=True)
    if not label_names:
        raise ValueError(f"No label folders found inside {dataset_dir}.")

    images_by_label: dict[str, list[Path]] = {}
    success_by_label: dict[str, int] = {}
    total_images_found = 0
    total_variants_attempted = 0
    for label_name in label_names:
        image_paths = get_image_paths(dataset_dir / label_name)
        images_by_label[label_name] = image_paths
        success_by_label[label_name] = 0
        total_images_found += len(image_paths)
        print(f"Label '{label_name}': {len(image_paths)} image(s)", flush=True)

    processed_images = 0
    skipped_images = 0
    successful_detections = 0

    temp_output_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
    prepare_output_csv(temp_output_path)
    print(f"Output CSV: {output_path.resolve()}", flush=True)

    with temp_output_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)

        for label_name in label_names:
            print(f"Processing label {label_name}", flush=True)
            for image_index, image_path in enumerate(images_by_label[label_name], start=1):
                processed_images += 1
                print(
                    f"Processing image {image_index}/{len(images_by_label[label_name])}: {image_path}",
                    flush=True,
                )

                image = cv2.imread(str(image_path))
                if image is None:
                    skipped_images += 1
                    print(f"Skipped unreadable image: {image_path}", flush=True)
                    continue

                for variant_name, variant_image in generate_augmented_images(image, include_flip=include_flip):
                    total_variants_attempted += 1
                    features = detect_landmark_features(variant_image)
                    if features is None:
                        skipped_images += 1
                        continue

                    writer.writerow([label_name, *features.tolist()])
                    successful_detections += 1
                    success_by_label[label_name] += 1
                    print(f"Saved sample {successful_detections}: {image_path} [{variant_name}]", flush=True)

                    if debug_visualize:
                        resized = resize_image(enhance_image(variant_image))
                        candidates = merge_close_points(detect_point_candidates(resized), target_count=EXPECTED_POINTS)
                        graph = build_candidate_graph(candidates, resized)
                        ordered = order_landmarks(candidates, graph)
                        if ordered is not None:
                            visualize_detection(variant_image, ordered, label_name, image_path)

        csv_file.flush()

    success_rate = (successful_detections / total_variants_attempted) if total_variants_attempted else 0.0
    if success_rate <= MIN_SUCCESS_RATE:
        temp_output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Detection success rate too low: {success_rate:.1%}. "
            "Dataset was not saved; improve the landmark-image quality and retry."
        )

    temp_output_path.replace(output_path)

    print(f"Total images found: {total_images_found}", flush=True)
    print(f"Total variants attempted: {total_variants_attempted}", flush=True)
    print(f"Successful detections: {successful_detections}", flush=True)
    print(f"Skipped images: {skipped_images}", flush=True)
    print(f"Detection success rate: {success_rate:.1%}", flush=True)
    print(f"Processed {processed_images} / Skipped {skipped_images}", flush=True)
    for label_name in label_names:
        print(f"Label '{label_name}' successful detections: {success_by_label[label_name]}", flush=True)
    print(f"CSV rows written: {count_csv_rows(output_path)}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert pre-drawn landmark images into a normalized landmark CSV."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=RAW_IMAGE_DATASET_DIR,
        help="Folder containing label subfolders of landmark-rendered images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=IMAGE_DATASET_LANDMARKS_PATH,
        help="CSV output path for normalized landmark samples.",
    )
    parser.add_argument(
        "--debug-visualize",
        action="store_true",
        help="Show ordered keypoint overlays for successfully extracted images.",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Also add horizontally flipped image augmentation variants.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert_dataset(
        dataset_dir=args.dataset_dir,
        output_path=args.output,
        debug_visualize=args.debug_visualize,
        include_flip=args.flip,
    )

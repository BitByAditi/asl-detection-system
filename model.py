from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DATASET_COLUMNS,
    DATASET_PATH,
    IMAGE_DATASET_LANDMARKS_PATH,
    LANDMARK_FEATURE_COUNT,
    MODEL_PATH,
    TEST_SIZE,
    TRAIN_RANDOM_STATE,
)

MODEL_V2_PATH = MODEL_PATH.parent / "model_v2.pkl"
V2_LANDMARK_COUNT = 21
V2_COORD_FEATURE_COUNT = V2_LANDMARK_COUNT * 2
V2_DISTANCE_FEATURE_COUNT = (V2_LANDMARK_COUNT * (V2_LANDMARK_COUNT - 1)) // 2
V2_FEATURE_COUNT = V2_COORD_FEATURE_COUNT + V2_DISTANCE_FEATURE_COUNT


def extract_features(landmarks: Iterable[float], mirror: bool = False) -> list[float]:
    values = list(landmarks)
    if len(values) != LANDMARK_FEATURE_COUNT:
        raise ValueError(
            f"Expected {LANDMARK_FEATURE_COUNT} landmark values, got {len(values)}"
        )

    if LANDMARK_FEATURE_COUNT % 21 != 0:
        raise ValueError(f"Feature count {LANDMARK_FEATURE_COUNT} is not divisible by 21 landmarks.")

    point_dims = LANDMARK_FEATURE_COUNT // 21
    points = np.array(values, dtype=np.float32).reshape(-1, point_dims)
    if mirror:
        points[:, 0] = 1.0 - points[:, 0]

    wrist = points[0]
    points = points - wrist

    max_val = np.max(np.abs(points))
    if max_val > 0:
        points = points / max_val

    return points.flatten().tolist()


def normalize_landmarks(landmarks: Iterable[float]) -> list[float]:
    return extract_features(landmarks)


def extract_features_v2(landmarks: Iterable[float], mirror: bool = False) -> list[float]:
    values = list(landmarks)
    if len(values) % V2_LANDMARK_COUNT != 0:
        raise ValueError(
            f"Expected landmark values divisible by {V2_LANDMARK_COUNT}, got {len(values)}"
        )

    point_dims = len(values) // V2_LANDMARK_COUNT
    if point_dims < 2:
        raise ValueError(f"Expected landmarks with at least x and y coordinates, got {point_dims}.")

    points = np.array(values, dtype=np.float32).reshape(-1, point_dims)
    coords = points[:, :2].copy()
    if mirror:
        coords[:, 0] = 1.0 - coords[:, 0]

    coords = coords - coords[0]
    scale = float(np.linalg.norm(coords, axis=1).max()) if coords.size else 0.0
    if scale > 0:
        coords = coords / scale

    flat = coords.flatten()
    distances: list[float] = []
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            distances.append(float(np.linalg.norm(coords[i] - coords[j])))

    features = np.concatenate([flat, np.asarray(distances, dtype=np.float32)])
    return features.astype(np.float32).tolist()


def normalize_landmarks_v2(landmarks: Iterable[float]) -> list[float]:
    return extract_features_v2(landmarks)


def get_default_dataset_path() -> Path:
    if IMAGE_DATASET_LANDMARKS_PATH.exists():
        return IMAGE_DATASET_LANDMARKS_PATH
    return DATASET_PATH


def ensure_dataset_file(dataset_path: Path | None = None) -> Path:
    target_path = dataset_path or get_default_dataset_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if not target_path.exists():
        with target_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(DATASET_COLUMNS)

    return target_path


def append_sample(label: str, landmarks: Iterable[float], dataset_path: Path | None = None) -> None:
    if not label:
        raise ValueError("Label must not be empty.")

    target_path = ensure_dataset_file(dataset_path)
    values = list(landmarks)
    if len(values) != LANDMARK_FEATURE_COUNT:
        raise ValueError(
            f"Expected {LANDMARK_FEATURE_COUNT} feature values, got {len(values)}"
        )

    with target_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([label, *values])


def load_dataset(dataset_path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    target_path = dataset_path or get_default_dataset_path()

    if not target_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {target_path}. Convert images or collect samples first."
        )

    with target_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty. Convert images or collect samples first.")

    if "label" not in (reader.fieldnames or []):
        raise ValueError("Dataset must include a 'label' column.")

    feature_columns = DATASET_COLUMNS[1:]
    missing_columns = [column for column in feature_columns if column not in (reader.fieldnames or [])]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing feature columns: {', '.join(missing_columns[:5])}"
        )

    labels = np.array([row["label"] for row in rows], dtype=object)
    features = np.array(
        [[float(row[column]) for column in feature_columns] for row in rows],
        dtype=np.float32,
    )
    return features, labels


def load_dataset_v2(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Convert images or collect samples first."
        )

    with dataset_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty. Convert images or collect samples first.")

    fieldnames = reader.fieldnames or []
    if "label" not in fieldnames:
        raise ValueError("Dataset must include a 'label' column.")

    x_columns = [f"x{i}" for i in range(V2_LANDMARK_COUNT)]
    y_columns = [f"y{i}" for i in range(V2_LANDMARK_COUNT)]
    z_columns = [f"z{i}" for i in range(V2_LANDMARK_COUNT)]

    missing_xy = [column for column in [*x_columns, *y_columns] if column not in fieldnames]
    if missing_xy:
        raise ValueError(f"Dataset is missing x/y columns: {', '.join(missing_xy[:5])}")

    has_z = all(column in fieldnames for column in z_columns)
    labels = np.array([row["label"] for row in rows], dtype=object)

    feature_rows: list[list[float]] = []
    for row in rows:
        landmarks: list[float] = []
        for index in range(V2_LANDMARK_COUNT):
            landmarks.append(float(row[f"x{index}"]))
            landmarks.append(float(row[f"y{index}"]))
            if has_z:
                landmarks.append(float(row[f"z{index}"]))

        feature_rows.append(extract_features_v2(landmarks))

    features = np.asarray(feature_rows, dtype=np.float32)
    return features, labels


class SignLanguageModel:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.pipeline: Pipeline | None = None

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            self.pipeline = None
            return False

        self.pipeline = joblib.load(self.model_path)
        return True

    def save(self) -> None:
        if self.pipeline is None:
            raise ValueError("No trained model is available to save.")

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.model_path)

    def train(self, dataset_path: Path | None = None) -> dict[str, object]:
        X, y = load_dataset(dataset_path)
        unique_labels, counts = np.unique(y, return_counts=True)

        if len(unique_labels) < 2:
            raise ValueError("Training requires samples from at least 2 labels.")

        stratify = y if counts.min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=TRAIN_RANDOM_STATE,
            stratify=stratify,
        )

        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=20,
                        random_state=TRAIN_RANDOM_STATE,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        accuracy = float(self.pipeline.score(X_test, y_test))
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        self.save()

        return {
            "accuracy": accuracy,
            "report": report,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "labels": sorted(unique_labels.tolist()),
        }

    def predict(self, landmarks: Iterable[float]) -> tuple[str, float] | None:
        if self.pipeline is None:
            return None

        features = normalize_landmarks(landmarks)
        sample = np.array([features], dtype=np.float32)

        label: str
        confidence = 1.0
        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba(sample)[0]
            best_index = int(np.argmax(probabilities))
            confidence = float(probabilities[best_index])
            classes = getattr(self.pipeline, "classes_", None)
            if classes is None and hasattr(self.pipeline, "named_steps"):
                classifier = self.pipeline.named_steps.get("classifier")
                classes = getattr(classifier, "classes_", None)

            if classes is not None:
                label = str(classes[best_index])
            else:
                label = str(self.pipeline.predict(sample)[0])
        else:
            label = str(self.pipeline.predict(sample)[0])

        return label, confidence


class SignLanguageModelV2:
    def __init__(self, model_path: Path = MODEL_V2_PATH) -> None:
        self.model_path = model_path
        self.pipeline: Pipeline | None = None

    def is_ready(self) -> bool:
        return self.pipeline is not None

    def load(self) -> bool:
        if not self.model_path.exists():
            self.pipeline = None
            return False

        self.pipeline = joblib.load(self.model_path)
        return True

    def save(self) -> None:
        if self.pipeline is None:
            raise ValueError("No trained model is available to save.")

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, self.model_path)

    def train(self, dataset_path: Path) -> dict[str, object]:
        X, y = load_dataset_v2(dataset_path)
        unique_labels, counts = np.unique(y, return_counts=True)

        if len(unique_labels) < 2:
            raise ValueError("Training requires samples from at least 2 labels.")

        stratify = y if counts.min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=TRAIN_RANDOM_STATE,
            stratify=stratify,
        )

        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=TRAIN_RANDOM_STATE,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_train, y_train)

        y_pred = self.pipeline.predict(X_test)
        accuracy = float(self.pipeline.score(X_test, y_test))
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        self.save()

        return {
            "accuracy": accuracy,
            "report": report,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "labels": sorted(unique_labels.tolist()),
        }

    def predict(self, landmarks: Iterable[float]) -> tuple[str, float] | None:
        if self.pipeline is None:
            return None

        features = normalize_landmarks_v2(landmarks)
        sample = np.array([features], dtype=np.float32)

        label: str
        confidence = 1.0
        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba(sample)[0]
            best_index = int(np.argmax(probabilities))
            confidence = float(probabilities[best_index])
            classes = getattr(self.pipeline, "classes_", None)
            if classes is None and hasattr(self.pipeline, "named_steps"):
                classifier = self.pipeline.named_steps.get("classifier")
                classes = getattr(classifier, "classes_", None)

            if classes is not None:
                label = str(classes[best_index])
            else:
                label = str(self.pipeline.predict(sample)[0])
        else:
            label = str(self.pipeline.predict(sample)[0])

        return label, confidence

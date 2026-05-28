from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "artifacts"
PROCESSED_DATASET_DIR = BASE_DIR / "processed_combine_asl_dataset 3"
RAW_IMAGE_DATASET_DIR = PROCESSED_DATASET_DIR

CAMERA_INDEX = 0
DISPLAY_WINDOW_NAME = "Sign AI"

HANDS_MAX_NUM_HANDS = 2
HANDS_MIN_DETECTION_CONFIDENCE = 0.7
HANDS_MIN_TRACKING_CONFIDENCE = 0.75

DATASET_PATH = DATA_DIR / "landmarks_dataset.csv"
IMAGE_DATASET_LANDMARKS_PATH = DATA_DIR / "landmarks.csv"
FEEDBACK_DATA_PATH = DATA_DIR / "feedback_data.csv"
MERGED_DATASET_PATH = DATA_DIR / "merged_training_data.csv"
MODEL_PATH = MODEL_DIR / "sign_language_model.pkl"

LANDMARK_FEATURE_COUNT = 42
DATASET_COLUMNS = [
    "label",
    *[
        axis + str(landmark_index)
        for landmark_index in range(21)
        for axis in ("x", "y")
    ],
]

TEST_SIZE = 0.2
TRAIN_RANDOM_STATE = 42

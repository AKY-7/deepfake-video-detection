"""
Reproducible Training, Validation Calibration, and Evaluation Pipeline
for: "Deepfake Video Detection Framework for Mitigating Misinformation
and Impersonation Threats" (Celeb-DF v2, Leak-Free Split Protocol).
"""

import os
import json
import subprocess
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

SEED = 42
N_MAX = 15
IMG_SIZE = (224, 224)
ALPHA_MEAN = 0.60
TOP_K = 3
CALIBRATED_TAU = 0.25166  # Rounded to 0.2517 in paper & app.py


def build_two_stage_xception(unfreeze_top_layers: int = 35) -> tf.keras.Model:
    """Construct Xception classifier with embedded [-1, 1] rescaling."""
    inputs = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="norm_minus1_1")(inputs)
    base = tf.keras.applications.Xception(
        include_top=False, weights="imagenet", pooling="avg", name="xception"
    )
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.Dropout(0.4, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="auth_prob")(x)
    return tf.keras.Model(inputs, outputs, name="xception_deepfake_detector")


def extract_untrimmed_haar_crops(
    video_path: str, window_idx: int, max_frames: int, cascade: cv2.CascadeClassifier
) -> np.ndarray:
    """Extract uniform 0%-trimmed Haar facial ROIs within temporal quarter w."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return np.empty((0, 224, 224, 3), dtype=np.uint8)

    q = max(1, total_frames // 4)
    start_f = min(total_frames - 1, window_idx * q)
    end_f = total_frames if window_idx == 3 else min(total_frames, (window_idx + 1) * q)
    stride = max(1, (end_f - start_f) // max_frames)

    crops = []
    for f_idx in range(start_f, end_f, stride)[:max_frames]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        roi = cv2.resize(frame[y : y + h, x : x + w], IMG_SIZE)
        crops.append(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

    cap.release()
    return np.asarray(crops, dtype=np.uint8)


def aggregate_video_score(frame_fake_probs: np.ndarray, alpha: float = ALPHA_MEAN, k: int = TOP_K) -> float:
    """Compute Hybrid Mean + Top-K manipulation risk score (Eqs. 3-5)."""
    s_mean = float(np.mean(frame_fake_probs))
    k_eff = min(k, len(frame_fake_probs))
    s_topk = float(np.mean(np.sort(frame_fake_probs)[::-1][:k_eff]))
    return alpha * s_mean + (1.0 - alpha) * s_topk


def select_youden_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Select validation ROC cutoff maximizing Youden's J = TPR - FPR (Eq. 6)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    best_idx = int(np.argmax(tpr - fpr))
    return float(thresholds[best_idx])


def bootstrap_auc_ci(y_true: np.ndarray, y_scores: np.ndarray, n_boot: int = 2000, seed: int = SEED):
    """Compute 95% non-parametric bootstrap confidence interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_scores[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_predictions(y_true: np.ndarray, y_scores: np.ndarray, threshold: float) -> dict:
    """Compute video-level accuracy, precision, recall, F1, AUC, and confusion counts."""
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    ci_low, ci_high = bootstrap_auc_ci(y_true, y_scores)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "precision": round(precision_score(y_true, y_pred) * 100.0, 2),
        "recall": round(recall_score(y_true, y_pred) * 100.0, 2),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_scores), 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def train_two_stage(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = SEED,
) -> tf.keras.Model:
    """Two-stage schedule: 2-epoch head warmup + 3-epoch top-35 fine-tuning."""
    tf.keras.utils.set_random_seed(seed)
    model = build_two_stage_xception(unfreeze_top_layers=35)

    # Phase 1: Warm up classifier head (2 epochs, lr = 1e-4)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        batch_size=64, epochs=2, verbose=1
    )

    # Phase 2: Unfreeze top 35 Keras layers (Blocks 11-14, 3 epochs, lr = 3e-5)
    base = model.get_layer("xception")
    base.trainable = True
    for layer in base.layers[:-35]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=2, restore_best_weights=True
        ),
    ]
    model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        batch_size=64, epochs=3, callbacks=callbacks, verbose=1
    )
    return model


if __name__ == "__main__":
    # Verify released results directly from repository CSV artifacts
    val_df = pd.read_csv("results/val_video_predictions.csv")
    test_df = pd.read_csv("results/test_set_video_predictions.csv")
    off_df = pd.read_csv("results/official_518_predictions.csv")

    tau_star = select_youden_threshold(val_df["y_fake"].values, val_df["v3_xcep_hybrid"].values)
    print(f"Calibrated validation Youden threshold tau* = {tau_star:.5f} (rounded: {tau_star:.4f})")
    print("Held-out test metrics (V4):", json.dumps(
        evaluate_predictions(test_df["y_fake"].values, test_df["v3_xcep_hybrid"].values, round(tau_star, 4))
    ))
    print("Official 518 metrics (Hybrid):", json.dumps(
        evaluate_predictions(off_df["y_fake"].values, off_df["s_hybrid"].values, round(tau_star, 4))
    ))

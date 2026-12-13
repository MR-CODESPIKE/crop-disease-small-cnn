#!/usr/bin/env python3
"""Train seven fresh 19-class crop disease models on Kaggle.

Expected Kaggle inputs:
  * Dataset slug: abdulumar2244/clean-crop-disease-19c-v1
      clean/ and splits.csv (original 37,944-row saved split)
  * Public supplement: MR-CODESPIKE/dataset at the pinned dataset revision
      supplement_manifest.csv and its 2,433 training-only images are fetched from the HF dataset repo

The supplement is appended to train only. Validation and test records are kept
exactly as supplied by splits.csv. No credentials, network uploads, source-image
copies, or test-driven model selection are used by this script.
"""
from __future__ import annotations

import csv
import concurrent.futures
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

SEED = 42
EXPECTED_BASE_SHA256 = "a5c5a536a3f5cf705f5850a3d45747d04a55ee27e89bd08f0c11dfd5c25b1a11"
BASE_COUNTS = {"train": 27080, "val": 3009, "test": 7855}
COMBINED_COUNTS = {"train": 29513, "val": 3009, "test": 7855}
EXPECTED_CLASSES = 19
HF_DATASET_REPO = "MR-CODESPIKE/dataset"
HF_DATASET_REVISION = "5b27682f72b598c4e827c9b8869894adb2123039"
HF_SUPPLEMENT_ROOT = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/{HF_DATASET_REVISION}/clean/supplement_additions"
HF_SUPPLEMENT_MANIFEST_URL = f"{HF_SUPPLEMENT_ROOT}/supplement_manifest.csv"
HF_SUPPLEMENT_STATUS_URL = f"{HF_SUPPLEMENT_ROOT}/run_status.json"
EXPECTED_SUPPLEMENT_CLASS_COUNTS = {"rice__blb": 1434, "rice__healthy": 251,
                                    "maize__leaf_spot": 612, "maize__leaf_blight": 136}
EXPECTED_SUPPLEMENT_SOURCE_COUNTS = {"riceleafbd": 594, "banglariceleaf_blb": 1091,
                                     "up_maize_field": 748}
MXIT_REPOSITORY = "https://github.com/sabermehdipour/MXiT"
MXIT_COMMIT = "ace35d3b53d6606fa2ae2f5616799e8149cfa64c"
MXIT_SOURCE_SHA256 = "37c096cedd0f18323682ea7b2dff9a2c0b9384ac6d2688bc05886ec58a9b1a73"
MXIT_LICENSE_SHA256 = "0c3f3ed25f46855b4680ed6223136c8402e0ee3a06f07aab68b23cdb4af3a987"
OUTPUT_DIR = Path("/kaggle/working/crop_disease_7_models")
START_TIME = time.monotonic()
WALL_LIMIT_SECONDS = int(os.environ.get("WALL_LIMIT_SECONDS", "36000"))
ERRORS: list[dict] = []
MODEL_STATUS: dict[str, dict] = {}


def log(event: str, **fields):
    print(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "event": event, **fields}, default=str, sort_keys=True), flush=True)


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_status():
    atomic_json(OUTPUT_DIR / "run_status.json", {
        "started_utc": RUN_STARTED_UTC, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.monotonic() - START_TIME, 2),
        "wall_limit_seconds": WALL_LIMIT_SECONDS, "models": MODEL_STATUS, "errors": ERRORS,
    })


def check_wall():
    if time.monotonic() - START_TIME >= WALL_LIMIT_SECONDS:
        raise TimeoutError(f"Configured wall-clock limit ({WALL_LIMIT_SECONDS}s) reached")


def guarded_model(name, fn, *args):
    MODEL_STATUS[name] = {"status": "running", "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_status()
    try:
        result = fn(*args)
        MODEL_STATUS[name].update({"status": "complete", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        write_status()
        return result
    except Exception as exc:
        err = {"model": name, "type": type(exc).__name__, "message": str(exc),
               "traceback": traceback.format_exc()[-10000:]}
        ERRORS.append(err)
        MODEL_STATUS[name] = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                              "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        log("model_failed", model=name, error_type=type(exc).__name__, error=str(exc))
        write_status()
        return None


def find_inputs():
    root = Path("/kaggle/input")
    if not root.is_dir():
        raise FileNotFoundError("/kaggle/input is absent; run this script inside Kaggle with the cleaned dataset attached")
    split_candidates = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        here = Path(current)
        if "splits.csv" in files:
            split_candidates.append(here / "splits.csv")
    valid = []
    for manifest in split_candidates:
        if manifest.parent.name == "clean":
            clean = manifest.parent
        elif (manifest.parent / "clean").is_dir():
            clean = manifest.parent / "clean"
        else:
            continue
        if clean.is_dir():
            valid.append((clean, manifest))
    if len(valid) != 1:
        raise RuntimeError(f"Expected exactly one clean/ + splits.csv input, found {len(valid)} candidates: {[str(x[1]) for x in valid]}")
    return valid[0]


def download_supplement(output_root: Path) -> Path:
    """Download the pinned public training-only supplement, verifying every file."""
    root = output_root / "supplement_data"
    image_root = root / "train_additions"
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "supplement_manifest.csv"
    status_path = output_root / "supplement_run_status.json"
    request_headers = {"User-Agent": "crop-disease-seven-model-training/1.0"}
    with urllib.request.urlopen(urllib.request.Request(HF_SUPPLEMENT_MANIFEST_URL, headers=request_headers), timeout=60) as response:
        manifest_bytes = response.read()
    temp_manifest = manifest_path.with_suffix(".csv.part")
    temp_manifest.write_bytes(manifest_bytes)
    temp_manifest.replace(manifest_path)
    with urllib.request.urlopen(urllib.request.Request(HF_SUPPLEMENT_STATUS_URL, headers=request_headers), timeout=60) as response:
        status_bytes = response.read()
    status = json.loads(status_bytes.decode("utf-8"))
    if status.get("state") != "complete" or not status.get("original_splits_unchanged"):
        raise RuntimeError("Pinned supplement status is not complete or does not preserve the original split")
    if status.get("splits_sha256_before") != EXPECTED_BASE_SHA256 or status.get("original_splits_sha256_after") != EXPECTED_BASE_SHA256:
        raise RuntimeError("Pinned supplement status refers to a different original split manifest")
    atomic_json(status_path, status)
    rows = read_csv(manifest_path)
    if len(rows) != 2433:
        raise RuntimeError(f"Expected 2,433 supplement rows, got {len(rows)}")
    required = {"relative_path", "split", "target_class", "source_id", "source_name", "source_record_url",
                "source_license", "license_url", "attribution", "normalized_sha256", "bytes"}
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError(f"Pinned supplement manifest is missing required source/license fields: {sorted(required-set(rows[0]) if rows else required)}")
    if any(row.get("split") != "train" for row in rows):
        raise RuntimeError("Supplement manifest contains a non-training image")
    if dict(Counter(row["target_class"] for row in rows)) != EXPECTED_SUPPLEMENT_CLASS_COUNTS:
        raise RuntimeError("Supplement class counts do not match the pinned run-status manifest")
    if dict(Counter(row["source_id"] for row in rows)) != EXPECTED_SUPPLEMENT_SOURCE_COUNTS:
        raise RuntimeError("Supplement source counts do not match the pinned run-status manifest")
    def fetch_one(row):
        relative = safe_relative(row["relative_path"])
        target = image_root / relative
        expected_bytes = int(row["bytes"])
        expected_sha = row["normalized_sha256"].lower()
        if target.is_file() and target.stat().st_size == expected_bytes:
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest == expected_sha:
                return expected_bytes
        target.parent.mkdir(parents=True, exist_ok=True)
        remote = f"{HF_SUPPLEMENT_ROOT}/{urllib.parse.quote(relative.as_posix(), safe='/')}"
        request = urllib.request.Request(remote, headers=request_headers)
        error = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    payload = response.read()
                digest = hashlib.sha256(payload).hexdigest()
                if len(payload) != expected_bytes or digest != expected_sha:
                    raise RuntimeError(f"Supplement integrity mismatch: {row['relative_path']}")
                temp = target.with_name(target.name + ".part")
                temp.write_bytes(payload)
                temp.replace(target)
                return len(payload)
            except Exception as exc:
                error = exc
                if attempt < 3:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Could not download verified supplement file {row['relative_path']}: {type(error).__name__}")
    workers = max(1, min(12, env_int("SUPPLEMENT_DOWNLOAD_WORKERS", 8)))
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch_one, row) for row in rows]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            total_bytes += future.result()
            if index % 250 == 0 or index == len(futures):
                log("supplement_download_progress", completed=index, total=len(futures), bytes=total_bytes)
    atomic_json(output_root / "supplement_download_metadata.json", {
        "dataset_repo": HF_DATASET_REPO, "dataset_revision": HF_DATASET_REVISION,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "records": len(rows),
        "verified_bytes": total_bytes, "split_policy": "all supplement images are train-only",
        "class_counts": EXPECTED_SUPPLEMENT_CLASS_COUNTS, "source_counts": EXPECTED_SUPPLEMENT_SOURCE_COUNTS})
    return manifest_path


def safe_relative(value: str) -> Path:
    p = Path(value)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise RuntimeError(f"Unsafe relative image path: {value!r}")
    return p


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_supplement_image(manifest_path: Path, relative: Path):
    # The common layout is <kernel-source>/train_additions/<relative_path>.
    candidates = [manifest_path.parent / "train_additions" / relative,
                  manifest_path.parent / "clean" / "supplement_additions" / relative,
                  manifest_path.parent / "supplement_additions" / relative]
    # Some packaged versions keep train_additions under a nested data folder.
    candidates.extend(manifest_path.parent.glob("**/train_additions"))
    for p in candidates:
        if p.is_dir():
            p = p / relative
        if p.is_file():
            return p.resolve()
    # Also accept explicit relative_path prefixed by train_additions or a clean/... path.
    for root in (manifest_path.parent, manifest_path.parent / "clean"):
        p = root / relative
        if p.is_file():
            return p.resolve()
    return None


def validate_and_build_records(clean_dir: Path, split_csv: Path, supplement_csv: Path, out: Path):
    split_hash = hashlib.sha256(split_csv.read_bytes()).hexdigest()
    if split_hash != EXPECTED_BASE_SHA256:
        raise RuntimeError(f"Original split manifest SHA256 mismatch: got {split_hash}, expected {EXPECTED_BASE_SHA256}")
    base = read_csv(split_csv)
    required = {"image_path", "class", "group", "split"}
    if not base or not required.issubset(base[0]):
        raise RuntimeError(f"splits.csv missing required columns: {sorted(required)}")
    base_counts = Counter(row["split"] for row in base)
    if dict(base_counts) != BASE_COUNTS or len(base) != sum(BASE_COUNTS.values()):
        raise RuntimeError(f"Base split row counts mismatch: {dict(base_counts)}; expected {BASE_COUNTS}")
    classes = sorted({row["class"] for row in base})
    if len(classes) != EXPECTED_CLASSES:
        raise RuntimeError(f"Expected exactly {EXPECTED_CLASSES} base classes, got {len(classes)}")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    records = {s: [] for s in ("train", "val", "test")}
    seen_paths = set()
    missing = []
    for row in base:
        split, cname = row["split"], row["class"]
        if split not in records or cname not in class_to_idx:
            raise RuntimeError(f"Unexpected split or class in original CSV: {row}")
        rel = safe_relative(row["image_path"])
        image = (clean_dir / rel).resolve()
        if not image.is_file():
            missing.append(row["image_path"])
        if str(image) in seen_paths:
            raise RuntimeError(f"Duplicate original image record: {row['image_path']}")
        seen_paths.add(str(image))
        records[split].append({"path": image, "relative_path": row["image_path"], "class": cname,
                               "label": class_to_idx[cname], "split": split, "source": "base"})
    if missing:
        raise FileNotFoundError(f"{len(missing)} original split images are missing; examples={missing[:8]}")

    supplement = read_csv(supplement_csv)
    if not supplement:
        raise RuntimeError("Supplement manifest is empty")
    headers = set(supplement[0])
    required_supplement_fields = {"relative_path", "split", "target_class", "source_id", "source_name",
                                  "source_record_url", "source_license", "license_url", "attribution",
                                  "normalized_sha256", "bytes"}
    if not required_supplement_fields.issubset(headers):
        raise RuntimeError(f"Supplement manifest is missing fields required for training and attribution: {sorted(required_supplement_fields-headers)}")
    bad_splits = sorted({r.get("split", "") for r in supplement if r.get("split") != "train"})
    if bad_splits:
        raise RuntimeError(f"Supplement records must all be train; found split values {bad_splits}")
    if len(supplement) != 2433:
        raise RuntimeError(f"Supplement record count mismatch: got {len(supplement)}, expected 2433")
    sup_classes = {r["target_class"] for r in supplement}
    if not sup_classes.issubset(set(classes)):
        raise RuntimeError(f"Supplement contains classes outside the original taxonomy: {sorted(sup_classes-set(classes))}")
    supplement_class_counts = dict(Counter(r["target_class"] for r in supplement))
    if supplement_class_counts != EXPECTED_SUPPLEMENT_CLASS_COUNTS:
        raise RuntimeError(f"Supplement class-count mismatch: {supplement_class_counts}")
    supplement_source_counts = dict(Counter(r["source_id"] for r in supplement))
    if supplement_source_counts != EXPECTED_SUPPLEMENT_SOURCE_COUNTS:
        raise RuntimeError(f"Supplement source-count mismatch: {supplement_source_counts}")
    if any(not all(r.get(k, "").strip() for k in ("source_id", "source_name", "source_record_url", "source_license", "license_url", "attribution")) for r in supplement):
        raise RuntimeError("A supplement row is missing source-specific license/attribution metadata")
    if any(r["source_license"] not in {"CC BY 4.0", "CC0 1.0"} for r in supplement):
        raise RuntimeError("Supplement contains an unrecognized source license; review the manifest before training")
    sup_missing, sup_seen = [], set()
    for row in supplement:
        rel_text = row["relative_path"]
        rel = safe_relative(rel_text)
        image = resolve_supplement_image(supplement_csv, rel)
        if image is None:
            sup_missing.append(rel_text)
            continue
        cname = row["target_class"]
        if str(image) in seen_paths or str(image) in sup_seen:
            raise RuntimeError(f"Duplicate supplement image or overlap with base: {rel_text}")
        sup_seen.add(str(image))
        # Preserve each manifest field, including source/licensing attribution, on the row.
        records["train"].append({"path": image, "relative_path": rel_text, "class": cname,
                                 "label": class_to_idx[cname], "split": "train", "source": "supplement",
                                 "supplement_metadata": dict(row)})
    if sup_missing:
        raise FileNotFoundError(f"{len(sup_missing)} supplement images missing; examples={sup_missing[:8]}")
    combined_counts = {s: len(records[s]) for s in records}
    if combined_counts != COMBINED_COUNTS:
        raise RuntimeError(f"Combined split counts mismatch: {combined_counts}, expected {COMBINED_COUNTS}")
    combined_classes = {r["class"] for rr in records.values() for r in rr}
    if combined_classes != set(classes):
        raise RuntimeError("Combined dataset class set differs from original")
    # Publish exact source manifests as provenance; do not copy any source images.
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(supplement_csv, out / "supplement_manifest_used.csv")
    with (out / "splits_manifest_used.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["image_path", "class", "group", "split", "source", "source_manifest_path"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in base:
            w.writerow({"image_path": row["image_path"], "class": row["class"], "group": row["group"],
                        "split": row["split"], "source": "base", "source_manifest_path": str(split_csv)})
        for r in records["train"]:
            if r["source"] == "supplement":
                w.writerow({"image_path": r["relative_path"], "class": r["class"], "group": "",
                            "split": "train", "source": "supplement", "source_manifest_path": str(supplement_csv)})
    # Full license/source columns remain verbatim in supplement_manifest_used.csv.
    return records, classes, {"original_counts": dict(base_counts), "combined_counts": combined_counts,
                              "original_sha256": split_hash, "original_manifest": str(split_csv),
                              "supplement_manifest": str(supplement_csv), "supplement_rows": len(supplement),
                              "classes": classes}


# Reference architecture definitions copied from /tmp/train_both_models.redacted.py only.
def build_small_cnn_class():
    import torch.nn as nn
    class ResidualDownBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.act1 = nn.SiLU(inplace=True)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
            self.act2 = nn.SiLU(inplace=True)
            self.pool = nn.MaxPool2d(2)
        def forward(self, x):
            residual = self.skip(x)
            x = self.act1(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            return self.pool(self.act2(x + residual))
    class SmallCNN(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            channels = [32, 64, 128, 192, 256]
            blocks, in_ch = [], 3
            for out_ch in channels:
                blocks.append(ResidualDownBlock(in_ch, out_ch)); in_ch = out_ch
            self.features = nn.Sequential(*blocks)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.dropout = nn.Dropout(0.25)
            self.classifier = nn.Linear(channels[-1], n_classes)
        def forward(self, x):
            x = self.features(x)
            return self.classifier(self.dropout(self.pool(x).flatten(1)))
    return SmallCNN


def build_hybrid_class():
    """Create the standalone ~4.65M CNN plus spatial Transformer classifier."""
    import torch
    from torch import nn
    class ConvNormAct(nn.Sequential):
        def __init__(self, in_channels, out_channels, stride=1):
            super().__init__(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
                             nn.BatchNorm2d(out_channels), nn.GELU())
    class CNNStage(nn.Sequential):
        def __init__(self, in_channels, out_channels, stride):
            super().__init__(ConvNormAct(in_channels, out_channels, stride),
                             ConvNormAct(out_channels, out_channels))
    class TransformerBlock(nn.Module):
        def __init__(self, embed_dim=256, num_heads=4, mlp_ratio=4):
            super().__init__()
            self.norm1 = nn.LayerNorm(embed_dim)
            self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True, dropout=0.0)
            self.norm2 = nn.LayerNorm(embed_dim)
            self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * mlp_ratio), nn.GELU(),
                                     nn.Linear(embed_dim * mlp_ratio, embed_dim))
        def forward(self, x):
            normalized = self.norm1(x)
            attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
            x = x + attended
            return x + self.mlp(self.norm2(x))
    class HybridCNNTransformer5M(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            if num_classes <= 0: raise ValueError("num_classes must be positive")
            self.stem = nn.Sequential(ConvNormAct(3, 32, 2), ConvNormAct(32, 48, 2))
            self.stages = nn.Sequential(CNNStage(48, 96, 2), CNNStage(96, 160, 2), CNNStage(160, 256, 2))
            self.token_pool = nn.AdaptiveAvgPool2d((7, 7))
            self.position_embedding = nn.Parameter(torch.zeros(1, 49, 256))
            self.transformer = nn.Sequential(*[TransformerBlock(256, 4) for _ in range(4)])
            self.final_norm = nn.LayerNorm(256)
            self.classifier = nn.Linear(256, num_classes)
            nn.init.trunc_normal_(self.position_embedding, std=0.02)
        def forward(self, x):
            x = self.stages(self.stem(x))
            x = self.token_pool(x).flatten(2).transpose(1, 2)
            x = self.transformer(x + self.position_embedding)
            return self.classifier(self.final_norm(x.mean(dim=1)))
    return HybridCNNTransformer5M


def build_lsetnet(tf, num_classes, image_size):
    def se_block(x, name, reduction=16):
        channels = int(x.shape[-1])
        se = tf.keras.layers.GlobalAveragePooling2D(name=name + "_gap")(x)
        se = tf.keras.layers.Reshape((1, 1, channels), name=name + "_reshape")(se)
        se = tf.keras.layers.Dense(channels // reduction, activation="relu", name=name + "_reduce")(se)
        se = tf.keras.layers.Dense(channels, activation="sigmoid", name=name + "_expand")(se)
        return tf.keras.layers.Multiply(name=name + "_scale")([x, se])
    def residual_se_block(x, filters, name):
        shortcut = x
        if int(shortcut.shape[-1]) != filters:
            shortcut = tf.keras.layers.Conv2D(filters, 1, padding="same", name=name + "_shortcut_conv")(shortcut)
            shortcut = tf.keras.layers.BatchNormalization(name=name + "_shortcut_bn")(shortcut)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", name=name + "_conv1")(x)
        x = tf.keras.layers.BatchNormalization(name=name + "_bn1")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu", name=name + "_conv2")(x)
        x = tf.keras.layers.BatchNormalization(name=name + "_bn2")(x)
        x = se_block(x, name + "_se")
        x = tf.keras.layers.Add(name=name + "_residual_add")([shortcut, x])
        return tf.keras.layers.MaxPooling2D(2, name=name + "_pool")(x)
    @tf.keras.utils.register_keras_serializable(package="LSeTNet")
    class TransformerBlock(tf.keras.layers.Layer):
        def __init__(self, num_heads=4, ff_dim=512, **kwargs):
            super().__init__(**kwargs); self.num_heads, self.ff_dim = num_heads, ff_dim
        def build(self, input_shape):
            height, width, channels = int(input_shape[1]), int(input_shape[2]), int(input_shape[3])
            self.attention = tf.keras.layers.MultiHeadAttention(key_dim=channels // self.num_heads, num_heads=self.num_heads, name="mhsa")
            self.ff_dense1 = tf.keras.layers.Dense(self.ff_dim, activation="relu", name="ffn_dense1")
            self.ff_dense2 = tf.keras.layers.Dense(channels, name="ffn_dense2")
            self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="layernorm1")
            self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="layernorm2")
            self.reshape1 = tf.keras.layers.Reshape((height * width, channels), name="tokens")
            self.reshape2 = tf.keras.layers.Reshape((height, width, channels), name="feature_map")
            super().build(input_shape)
        def call(self, inputs, training=None):
            x = self.reshape1(inputs); attn = self.attention(x, x, training=training)
            x = self.layernorm1(x + attn)
            x = self.layernorm2(x + self.ff_dense2(self.ff_dense1(x)))
            return self.reshape2(x)
        def get_config(self):
            config = super().get_config(); config.update({"num_heads": self.num_heads, "ff_dim": self.ff_dim}); return config
    inputs = tf.keras.layers.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu", name="stem_conv")(inputs)
    x = tf.keras.layers.BatchNormalization(name="stem_bn")(x); x = se_block(x, "stem_se")
    x = tf.keras.layers.MaxPooling2D(2, name="stem_pool")(x)
    for filters in (128, 256, 512): x = residual_se_block(x, filters, f"res_se_{filters}")
    x = tf.keras.layers.Conv2D(512, 3, padding="same", activation="relu", name="final_conv")(x)
    x = tf.keras.layers.BatchNormalization(name="final_bn")(x); x = se_block(x, "final_se")
    x = tf.keras.layers.MaxPooling2D(2, name="final_pool")(x)
    x = TransformerBlock(num_heads=4, ff_dim=512, name="transformer")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dense(1024, activation="relu", name="classifier_hidden")(x)
    x = tf.keras.layers.Dropout(0.5, name="classifier_dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="classifier_19_classes")(x)
    return tf.keras.Model(inputs, outputs, name="LSeTNet")


def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def classification_metrics(y_true, y_pred, n_classes):
    import numpy as np
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    tp = np.diag(cm).astype(float); support = cm.sum(1).astype(float); pred_count = cm.sum(0).astype(float)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return cm, {"accuracy": float(tp.sum()/max(1, support.sum())), "macro_f1": float(f1.mean()),
                "precision": precision, "recall": recall, "f1": f1, "support": support}


def save_test_artifacts(out, classes, y_true, y_pred):
    import numpy as np
    cm, m = classification_metrics(y_true, y_pred, len(classes))
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    with (out / "per_class_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["class", "support", "precision", "recall", "f1"])
        for i, name in enumerate(classes):
            w.writerow([name, int(m["support"][i]), round(float(m["precision"][i]), 7), round(float(m["recall"][i]), 7), round(float(m["f1"][i]), 7)])
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}


def env_int(name, default): return int(os.environ.get(name, default))
def env_float(name, default): return float(os.environ.get(name, default))


def train_torch_model(model_name, factory, splits, classes, pretrained=False, model_id=None,
                      epochs_default=16, image_size=None):
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from torchvision import transforms as T
    import timm
    from timm.data import resolve_data_config
    out = OUTPUT_DIR / model_name; out.mkdir(parents=True, exist_ok=True)
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = factory()
    cfg = resolve_data_config({}, model=model) if pretrained else {}
    size = image_size or (cfg.get("input_size", (3, 224, 224))[-1] if pretrained else 224)
    mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406))) if pretrained else (0.485, 0.456, 0.406)
    std = tuple(cfg.get("std", (0.229, 0.224, 0.225))) if pretrained else (0.229, 0.224, 0.225)
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=(0.68, 1.0), ratio=(0.85, 1.15)),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(p=0.2), T.RandomRotation(12),
                          T.ColorJitter(0.15, 0.15, 0.12, 0.025), T.ToTensor(), T.Normalize(mean, std),
                          T.RandomErasing(p=0.15, scale=(0.02, 0.12))])
    eval_tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])
    class Rows(Dataset):
        def __init__(self, rows, tfm): self.rows, self.tfm = rows, tfm
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            r = self.rows[i]
            with Image.open(r["path"]) as im: x = self.tfm(im.convert("RGB"))
            return x, r["label"]
    counts = Counter(r["label"] for r in splits["train"])
    sw = [1.0 / math.sqrt(counts[r["label"]]) for r in splits["train"]]
    gen = torch.Generator().manual_seed(SEED)
    sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True, generator=gen)
    workers = min(env_int("NUM_WORKERS", 4), os.cpu_count() or 1)
    batch = env_int(f"BATCH_SIZE_{model_name.upper()}", 32 if size >= 256 else 48)
    loader_args = {"num_workers": workers, "pin_memory": device.type == "cuda", "persistent_workers": workers > 0}
    train_loader = DataLoader(Rows(splits["train"], train_tf), batch_size=batch, sampler=sampler, **loader_args)
    val_loader = DataLoader(Rows(splits["val"], eval_tf), batch_size=batch, shuffle=False, **loader_args)
    test_loader = DataLoader(Rows(splits["test"], eval_tf), batch_size=batch, shuffle=False, **loader_args)
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    max_epochs = env_int(f"EPOCHS_{model_name.upper()}", epochs_default)
    patience = env_int(f"PATIENCE_{model_name.upper()}", 5 if pretrained else 4)
    if pretrained:
        head_ids = {id(p) for p in model.get_classifier().parameters()} if hasattr(model, "get_classifier") else set()
        head = [p for p in model.parameters() if id(p) in head_ids]
        body = [p for p in model.parameters() if id(p) not in head_ids]
        if not head: head, body = list(model.parameters()), []
        lr = env_float("PRETRAINED_BACKBONE_LR", 1e-5)
        optimizer = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=env_float("SCRATCH_LR", 3e-4), weight_decay=1e-4)
    total_epochs = max_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_epoch, stale, history = -1.0, 0, 0, []
    ckpt = out / "best_model.pt"
    started = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        check_wall(); model.train(); losses, seen = 0.0, 0
        for xb, yb in train_loader:
            check_wall(); xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(xb); loss = criterion(logits, yb)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            losses += float(loss.detach()) * len(yb); seen += len(yb)
        scheduler.step(); model.eval(); vy, vp, vloss, vn = [], [], 0.0, 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(xb); loss = criterion(logits, yb)
                vloss += float(loss) * len(yb); vn += len(yb)
                vp.extend(logits.argmax(1).cpu().tolist()); vy.extend(yb.cpu().tolist())
        _, vm = classification_metrics(vy, vp, len(classes))
        row = {"epoch": epoch, "train_loss": losses/max(1, seen), "val_loss": vloss/max(1, vn),
               "val_macro_f1": vm["macro_f1"], "val_accuracy": vm["accuracy"],
               "learning_rate_backbone": optimizer.param_groups[0]["lr"], "learning_rate_head": optimizer.param_groups[-1]["lr"]}
        history.append(row); log("epoch_complete", model=model_name, **row)
        with (out / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
        if vm["macro_f1"] > best:
            best, best_epoch, stale = vm["macro_f1"], epoch, 0
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "epoch": epoch, "val_macro_f1": best}, ckpt)
        else: stale += 1
        atomic_json(out / "metrics_progress.json", {"best_val_macro_f1": best, "best_epoch": best_epoch, "epochs_completed": epoch})
        if stale >= patience:
            log("early_stopping", model=model_name, epoch=epoch, patience=patience); break
    del train_loader, val_loader
    if not ckpt.is_file(): raise RuntimeError("No validation-selected checkpoint produced")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"]); model.to(device).eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp): logits = model(xb)
            y_pred.extend(logits.argmax(1).cpu().tolist()); y_true.extend(yb.tolist())
    test = save_test_artifacts(out, classes, y_true, y_pred)
    summary = {"model": model_name, "architecture": model_id or model_name, "parameter_count": params,
               "initialization": "ImageNet pretrained" if pretrained else "random initialization (scratch)",
               "pretrained_weights": ("timm ImageNet-1k weights" if pretrained else
                                       ("No pretrained MXiT weights supplied; random initialization from scratch" if model_name == "mxit_xs" else None)),
               "input_size": size, "normalization_mean": mean, "normalization_std": std,
               "classes": classes, "seed": SEED, "device": str(device), "amp_enabled": amp,
               "epochs_requested": max_epochs, "epochs_completed": len(history), "patience": patience,
               "best_epoch_by_validation_macro_f1": best_epoch, "best_validation_macro_f1": best,
               "train_count": len(splits["train"]), "validation_count": len(splits["val"]),
               "test_count": len(splits["test"]), "test": test,
               "training_seconds": round(time.monotonic()-started, 2),
               "checkpoint_selection": "validation macro-F1; test evaluated once after checkpoint restoration"}
    atomic_json(out / "metrics.json", summary)
    atomic_json(out / "model_metadata.json", {"architecture": model_id or model_name, "parameter_count": params,
                "initialization": summary["initialization"], "pretrained_weights": summary["pretrained_weights"],
                "augmentation": ["RandomResizedCrop", "horizontal/vertical flip", "mild rotation", "ColorJitter", "RandomErasing"],
                "optimizer": "AdamW", "model_specific_normalization": {"mean": mean, "std": std}})
    del model, test_loader
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return summary


def ensure_mxit_source():
    """Fetch the pinned official MXiT source and its complete license notice."""
    source_dir = OUTPUT_DIR / "third_party" / "MXiT"
    source_dir.mkdir(parents=True, exist_ok=True)
    expected = {"mxit.py": MXIT_SOURCE_SHA256, "LICENSE": MXIT_LICENSE_SHA256}
    for filename, expected_hash in expected.items():
        target = source_dir / filename
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_hash:
            continue
        url = f"https://raw.githubusercontent.com/sabermehdipour/MXiT/{MXIT_COMMIT}/{filename}"
        request = urllib.request.Request(url, headers={"User-Agent": "crop-disease-seven-model-training/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected_hash:
            raise RuntimeError(f"Official MXiT {filename} hash mismatch at pinned revision")
        temp = target.with_name(target.name + ".part")
        temp.write_bytes(payload)
        temp.replace(target)
    atomic_json(OUTPUT_DIR / "third_party" / "mxit_source.json", {
        "repository": MXIT_REPOSITORY, "commit": MXIT_COMMIT,
        "source_sha256": MXIT_SOURCE_SHA256, "license_sha256": MXIT_LICENSE_SHA256,
        "license_file": str(source_dir / "LICENSE")})
    return source_dir / "mxit.py"


def instantiate_mxit(num_classes):
    """Instantiate the official MXiT implementation with its published XS configuration."""
    source_file = ensure_mxit_source()
    spec = importlib.util.spec_from_file_location("_mxit_official_pinned", source_file)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the pinned official MXiT implementation")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    candidates = [getattr(mod, n, None) for n in ("MXiT", "MXiTClassifier", "MXiTModel", "mxit_xs", "create_model")]
    candidates = [c for c in candidates if callable(c)]
    if not candidates: raise AttributeError("mxit.py exposes none of MXiT/MXiTClassifier/MXiTModel/mxit_xs/create_model")
    ctor = candidates[0]
    config = {"num_classes": num_classes, "embed_dim": [64,112,196,196], "partial_dim": [28,32,64,64],
              "qk_dim": [16,16,16,16], "depth": [1,1,1,1]}
    try:
        sig = inspect.signature(ctor)
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        kwargs = config if accepts_kwargs else {k:v for k,v in config.items() if k in sig.parameters}
        missing_required = [p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty and
                            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) and p.name not in kwargs]
        if missing_required:
            raise TypeError(f"MXiT constructor requires unsupported arguments {missing_required}; signature={sig}")
        model = ctor(**kwargs)
    except (ValueError, TypeError) as exc:
        if isinstance(exc, TypeError): raise
        model = ctor(**config)
    if not hasattr(model, "parameters"): raise TypeError("MXiT constructor did not return a torch.nn.Module")
    parameter_count = sum(p.numel() for p in model.parameters())
    if not 1_000_000 <= parameter_count <= 1_200_000:
        raise RuntimeError(f"Official MXiT-XS parameter count is outside the expected ~1.10M range: {parameter_count}")
    return model


def train_mxit(splits, classes):
    model = instantiate_mxit(len(classes))
    return train_torch_model("mxit_xs", lambda: model, splits, classes, pretrained=False,
                             model_id="Official MXiT-XS (specified embed_dim/partial_dim/qk_dim/depth)", epochs_default=20, image_size=224)


def train_lsetnet(splits, classes):
    # Deliberately imported only after the six PyTorch model attempts have finished.
    import numpy as np
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    for gpu in gpus:
        try: tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e: log("tensorflow_memory_growth_notice", detail=str(e))
    image_size = env_int("LSET_IMAGE_SIZE", 248)
    batch_size = env_int("BATCH_SIZE_LSETNET", 16)
    max_epochs = env_int("EPOCHS_LSETNET", 16)
    patience = env_int("PATIENCE_LSETNET", 5)
    out = OUTPUT_DIR / "lsetnet"; out.mkdir(parents=True, exist_ok=True)
    counts = Counter(r["label"] for r in splits["train"])
    sampling_probs = np.asarray([1.0 / math.sqrt(counts[i]) for i in range(len(classes))], dtype=np.float64)
    sampling_probs /= sampling_probs.sum()
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        tf.keras.layers.RandomRotation(0.035, seed=SEED+1),
        tf.keras.layers.RandomContrast(0.12, seed=SEED+2),
        tf.keras.layers.RandomBrightness(0.08, value_range=(0., 1.), seed=SEED+3),
    ], name="moderate_augmentation")
    def dataset(rows, training=False):
        paths = np.asarray([str(r["path"]) for r in rows]); labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if training:
            # Inverse-square-root class weighted sampling, with replacement, at fixed epoch length.
            class_datasets = []
            for i in range(len(classes)):
                sub = tf.data.Dataset.from_tensor_slices((paths[labels == i], labels[labels == i])).repeat()
                class_datasets.append(sub)
            ds = tf.data.Dataset.sample_from_datasets(class_datasets, weights=sampling_probs.tolist(), seed=SEED, stop_on_empty_dataset=False)
            ds = ds.take(len(rows))
        def decode(path, label):
            x = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            if training:
                x = tf.image.resize(x, (image_size + 24, image_size + 24))
                x = tf.image.random_crop(x, (image_size, image_size, 3))
            else:
                x = tf.image.resize(x, (image_size, image_size))
            x = tf.cast(x, tf.float32) / 255.0
            if training:
                x = aug(x, training=True)
                # Random-erasing rectangle; independent per example.
                erase_h = tf.random.uniform([], 1, max(2, image_size // 5), dtype=tf.int32)
                erase_w = tf.random.uniform([], 1, max(2, image_size // 5), dtype=tf.int32)
                top = tf.random.uniform([], 0, image_size - erase_h + 1, dtype=tf.int32)
                left = tf.random.uniform([], 0, image_size - erase_w + 1, dtype=tf.int32)
                yy, xx = tf.meshgrid(tf.range(image_size), tf.range(image_size), indexing="ij")
                erased = (yy >= top) & (yy < top + erase_h) & (xx >= left) & (xx < left + erase_w)
                x = tf.where(erased[..., None] & (tf.random.uniform([]) < 0.15), tf.ones_like(x) * 0.5, x)
            return x, label
        return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    train_ds, val_ds, test_ds = dataset(splits["train"], True), dataset(splits["val"]), dataset(splits["test"])
    model = build_lsetnet(tf, len(classes), image_size)
    params = int(model.count_params())
    if not 8_000_000 <= params <= 11_000_000:
        raise RuntimeError(f"LSeTNet parameter count unexpected: {params}")
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=env_float("LSET_LR", 1e-4), weight_decay=1e-4),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    class MacroF1(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            pred = np.argmax(self.model.predict(val_ds, verbose=0), axis=1)
            truth = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
            _, m = classification_metrics(truth, pred, len(classes))
            logs["val_macro_f1"] = m["macro_f1"]
            log("epoch_complete", model="lsetnet", epoch=epoch+1, val_macro_f1=m["macro_f1"])
    class StopAtWallLimit(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if time.monotonic() - START_TIME >= WALL_LIMIT_SECONDS:
                log("wall_limit_reached", model="lsetnet", completed_epoch=epoch+1)
                self.model.stop_training = True
    ckpt = out / "best_lsetnet.keras"
    callbacks = [MacroF1(),
                 tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_macro_f1", mode="max", save_best_only=True, verbose=1),
                 tf.keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=patience, restore_best_weights=True, verbose=1),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=2, min_lr=1e-7),
                 tf.keras.callbacks.CSVLogger(str(out / "training_history.csv"), append=False), StopAtWallLimit()]
    started = time.monotonic()
    history = model.fit(train_ds, validation_data=val_ds, epochs=max_epochs, callbacks=callbacks, verbose=2)
    if not ckpt.is_file(): raise RuntimeError("LSeTNet did not produce a best validation-macro-F1 checkpoint")
    # One held-out test pass after restoring the checkpoint selected exclusively on validation.
    best_model = tf.keras.models.load_model(ckpt)
    probabilities = best_model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probabilities, axis=1).tolist()
    y_true = [r["label"] for r in splits["test"]]
    test = save_test_artifacts(out, classes, y_true, y_pred)
    hist = history.history
    best_epoch = int(np.argmax(hist.get("val_macro_f1", [0])) + 1)
    summary = {"model": "lsetnet", "architecture": "LSeTNet authors' reference architecture (TensorFlow/Keras)",
               "parameter_count": params, "initialization": "random initialization from scratch; no pretrained LSeTNet weights supplied",
               "input_size": image_size, "classes": classes, "seed": SEED, "tensorflow_version": tf.__version__,
               "gpu_devices": [g.name for g in gpus], "epochs_requested": max_epochs,
               "epochs_completed": len(hist.get("loss", [])), "best_epoch_by_validation_macro_f1": best_epoch,
               "best_validation_macro_f1": float(max(hist.get("val_macro_f1", [0]))), "patience": patience,
               "train_count": len(splits["train"]), "validation_count": len(splits["val"]), "test_count": len(splits["test"]),
               "test": test, "training_seconds": round(time.monotonic()-started, 2),
               "checkpoint_selection": "validation macro-F1; test evaluated once after checkpoint restoration"}
    atomic_json(out / "metrics.json", summary)
    atomic_json(out / "model_metadata.json", {"architecture": summary["architecture"], "parameter_count": params,
                "initialization": summary["initialization"], "optimizer": "AdamW", "augmentation": "moderate flips, rotation, contrast, brightness; inverse-square-root class sampling"})
    return summary


def main():
    global RUN_STARTED_UTC
    RUN_STARTED_UTC = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything()
    clean_dir, split_csv = find_inputs()
    supplement_csv = download_supplement(OUTPUT_DIR)
    splits, classes, provenance = validate_and_build_records(clean_dir, split_csv, supplement_csv, OUTPUT_DIR)
    atomic_json(OUTPUT_DIR / "class_names.json", classes)
    provenance.update({"seed": SEED, "training_script": str(Path(__file__).resolve()),
                       "input_clean_root": str(clean_dir), "no_source_images_copied": True,
                       "no_credentials_or_uploads": True,
                       "mxit_initialization_note": "No pretrained MXiT weights are supplied; MXiT-XS is trained from random initialization."})
    atomic_json(OUTPUT_DIR / "training_provenance.json", provenance)
    log("inputs_verified", **provenance)
    # Keep the driver itself as an auditable provenance copy in the result directory.
    shutil.copy2(Path(__file__).resolve(), OUTPUT_DIR / "train_seven_models.py")

    try:
        import torch
        import torchvision  # noqa: F401
    except Exception as exc:
        raise RuntimeError("A working PyTorch/torchvision installation is required in the Kaggle image") from exc
    try:
        import timm
    except ImportError:
        log("dependency_install", package="timm", reason="required package is missing")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "timm"], check=True, timeout=600)
        import timm
    model_specs = [
        ("mobilevit_s", lambda: timm.create_model("mobilevit_s", pretrained=True, num_classes=len(classes)), True, "mobilevit_s", 16),
        ("efficientnet_b0", lambda: timm.create_model("efficientnet_b0", pretrained=True, num_classes=len(classes)), True, "efficientnet_b0", 16),
        ("convnext_tiny", lambda: timm.create_model("convnext_tiny", pretrained=True, num_classes=len(classes)), True, "convnext_tiny", 16),
        ("mxit_xs", lambda: instantiate_mxit(len(classes)), False, None, 20),
    ]
    for name, factory, pretrained, model_id, epochs in model_specs:
        if time.monotonic() - START_TIME >= WALL_LIMIT_SECONDS:
            MODEL_STATUS[name] = {"status": "skipped", "reason": "wall-clock limit reached"}; write_status(); continue
        if name == "mxit_xs":
            guarded_model(name, lambda: train_torch_model(name, factory, splits, classes, False, "Official MXiT-XS; no pretrained weights supplied (scratch)", epochs, 224))
        else:
            guarded_model(name, lambda n=name, f=factory, p=pretrained, mid=model_id, e=epochs: train_torch_model(n, f, splits, classes, p, mid, e))
    # Models 5 and 6: the hybrid constructor is embedded in this uploaded script,
    # followed by the copied-reference SmallCNN.
    try:
        if time.monotonic() - START_TIME >= WALL_LIMIT_SECONDS: raise TimeoutError("wall-clock limit reached")
        HybridCNNTransformer5M = build_hybrid_class()
        def hybrid_factory():
            model = HybridCNNTransformer5M(len(classes))
            n = sum(p.numel() for p in model.parameters())
            if not 4_500_000 <= n <= 5_500_000:
                raise RuntimeError(f"HybridCNNTransformer5M parameter count outside requested ~5M range: {n}")
            return model
        guarded_model("hybrid_cnn_transformer_5m", lambda: train_torch_model("hybrid_cnn_transformer_5m",
                     hybrid_factory, splits, classes, False,
                     "HybridCNNTransformer5M (bundled CNN plus spatial Transformer)", 20, 224))
    except Exception as exc:
        ERRORS.append({"model": "hybrid_cnn_transformer_5m", "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()[-10000:]})
        MODEL_STATUS["hybrid_cnn_transformer_5m"] = {"status": "failed", "error": str(exc)}; write_status()
    if time.monotonic() < START_TIME + WALL_LIMIT_SECONDS:
        SmallCNN = build_small_cnn_class()
        def small_factory():
            model = SmallCNN(len(classes))
            n = sum(p.numel() for p in model.parameters())
            if n != 1_964_691: raise RuntimeError(f"SmallCNN parameter count changed: {n}")
            return model
        guarded_model("small_cnn", lambda: train_torch_model("small_cnn", small_factory, splits, classes, False,
                     "SmallCNN ResidualDownBlock reference architecture (~1.96M)", 12, 256))
    else:
        MODEL_STATUS["small_cnn"] = {"status": "skipped", "reason": "wall-clock limit reached"}; write_status()
    # TensorFlow is imported only now, sequentially after PyTorch model training.
    if time.monotonic() < START_TIME + WALL_LIMIT_SECONDS:
        guarded_model("lsetnet", train_lsetnet, splits, classes)
    else:
        MODEL_STATUS["lsetnet"] = {"status": "skipped", "reason": "wall-clock limit reached"}; write_status()
    # Keep the attribution manifest and provenance, but do not retain source images in Kaggle outputs.
    shutil.rmtree(OUTPUT_DIR / "supplement_data", ignore_errors=True)
    write_status()
    log("run_finished", models={k:v.get("status") for k,v in MODEL_STATUS.items()}, errors=len(ERRORS))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Colab-ready & local CLI training entrypoint for Hearth AI (Two-Stage Pipeline).

Stage 1: Per-reading TabNet classifier  -> <out-dir>/hearth_tabnet.pth
Stage 2: 7-day Risk TabNet predictor    -> <out-dir>/hearth_risk_tabnet.pth

Examples:
    python train_colab.py --patients 200 --days 60 --readings-per-hour 24
    python train_colab.py --stage stage2 --sensor-db ./training_sensor.db --reuse-db
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_READINGS_PER_HOUR,
    RISK_MODEL_BATCH_SIZE,
    RISK_MODEL_EPOCHS,
    RISK_MODEL_LR,
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train Hearth AI Stage-1 (per-reading TabNet) and/or Stage-2 "
            "(7-day Risk TabNet) models on Colab or locally."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=("both", "stage1", "stage2"),
        default="both",
        help="Which training stage(s) to run.",
    )
    parser.add_argument(
        "--patients",
        type=int,
        default=200,
        help="Number of synthetic patients to generate when creating the dataset.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=60,
        help="Number of simulated days per patient.",
    )
    parser.add_argument(
        "--readings-per-hour",
        type=int,
        default=DEFAULT_READINGS_PER_HOUR,
        help="Sensor readings per patient per simulated hour (clamped to 1-24).",
    )
    parser.add_argument(
        "--sensor-db",
        type=str,
        default=None,
        help=(
            "Optional path to a SQLite sensor DB. If omitted or missing, "
            "synthetic data is generated into ./training_sensor.db (or the given path)."
        ),
    )
    parser.add_argument(
        "--reuse-db",
        action="store_true",
        help="Skip synthetic data generation if the sensor DB already exists.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="./trained_models",
        help="Directory where trained model checkpoints are saved.",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Copy trained checkpoint(s) into the Hearth AI project root directory.",
    )
    parser.add_argument(
        "--stage1-epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Training epochs for Stage-1 per-reading TabNet.",
    )
    parser.add_argument(
        "--stage1-batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Batch size for Stage-1 per-reading TabNet.",
    )
    parser.add_argument(
        "--stage1-max-samples",
        type=int,
        default=500_000,
        help="Maximum readings loaded for Stage-1 training.",
    )
    parser.add_argument(
        "--stage2-epochs",
        type=int,
        default=RISK_MODEL_EPOCHS,
        help="Training epochs for Stage-2 7-day Risk TabNet.",
    )
    parser.add_argument(
        "--stage2-batch-size",
        type=int,
        default=RISK_MODEL_BATCH_SIZE,
        help="Batch size for Stage-2 7-day Risk TabNet.",
    )
    parser.add_argument(
        "--stage2-lr",
        type=float,
        default=RISK_MODEL_LR,
        help="Learning rate for Stage-2 7-day Risk TabNet.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args(argv)


def _format_size(path: str) -> str:
    if not os.path.exists(path):
        return "missing"
    size = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _remove_sqlite_files(db_path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = db_path + suffix
        if os.path.exists(candidate):
            os.remove(candidate)


def main(argv=None) -> int:
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    t_start = time.time()

    readings_per_hour = max(1, min(24, int(args.readings_per_hour)))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    sensor_db = (
        os.path.abspath(args.sensor_db)
        if args.sensor_db
        else os.path.abspath("./training_sensor.db")
    )
    sensor_parent = os.path.dirname(sensor_db)
    if sensor_parent:
        os.makedirs(sensor_parent, exist_ok=True)

    # Point data.logger at the target sensor DB before importing modules that read it
    os.environ["HEARTH_SENSOR_DB"] = sensor_db

    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Report hardware environment
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        device_desc = f"CUDA GPU — {gpu_name} ({vram_gb:.1f} GB VRAM)"
    elif torch.backends.mps.is_available():
        device_desc = "Apple Silicon MPS"
    else:
        device_desc = "CPU"

    print("=" * 64)
    print("  HEARTH AI — Two-Stage Training Pipeline (Colab / CLI)")
    print("=" * 64)
    print(f"  PyTorch:           {torch.__version__}")
    print(f"  Hardware:          {device_desc} ({os.cpu_count() or 1} CPU cores)")
    print(f"  Stage(s):          {args.stage}")
    print(f"  Sensor DB:         {sensor_db}")
    print(f"  Output Dir:        {out_dir}")
    print(f"  Seed:              {args.seed}")
    print("=" * 64)

    from data import generator as data_generator

    db_exists = os.path.exists(sensor_db) and os.path.getsize(sensor_db) > 0
    if db_exists and (args.reuse_db or args.sensor_db is not None):
        print(f"\n[DATA] Reusing existing sensor DB: {sensor_db} ({_format_size(sensor_db)})")
    else:
        if os.path.exists(sensor_db):
            print(f"\n[DATA] Removing stale sensor DB before regeneration: {sensor_db}")
            _remove_sqlite_files(sensor_db)
        print(
            f"\n[DATA] Generating dataset: {args.patients} patients × {args.days} days "
            f"× {readings_per_hour} readings/hr → {sensor_db}"
        )
        t_gen = time.time()
        data_generator.generate_to_db(
            num_patients=args.patients,
            num_days=args.days,
            readings_per_hour=readings_per_hour,
            seed=args.seed,
            sensor_db_path=sensor_db,
        )
        print(f"[DATA] Generation finished in {time.time() - t_gen:.1f}s ({_format_size(sensor_db)})")

    stage1_path = os.path.join(out_dir, "hearth_tabnet.pth")
    stage2_path = os.path.join(out_dir, "hearth_risk_tabnet.pth")

    if args.stage in ("both", "stage1"):
        from model.engine import TabNetEngine

        print(f"\n[STAGE 1] Training per-reading TabNet → {stage1_path}")
        t_s1 = time.time()
        engine = TabNetEngine(checkpoint_path=stage1_path)
        engine.train_from_db(
            max_samples=args.stage1_max_samples,
            epochs=args.stage1_epochs,
            batch_size=args.stage1_batch_size,
            sensor_db_path=sensor_db,
        )
        print(
            f"[STAGE 1] Complete in {time.time() - t_s1:.1f}s "
            f"→ {stage1_path} ({_format_size(stage1_path)})"
        )

    if args.stage in ("both", "stage2"):
        from model.predictor import PredictionEngine

        print(f"\n[STAGE 2] Training 7-day Risk TabNet → {stage2_path}")
        t_s2 = time.time()
        predictor = PredictionEngine(checkpoint_path=stage2_path)
        predictor.train_from_db(
            epochs=args.stage2_epochs,
            batch_size=args.stage2_batch_size,
            lr=args.stage2_lr,
            output_path=stage2_path,
            sensor_db_path=sensor_db,
        )
        print(
            f"[STAGE 2] Complete in {time.time() - t_s2:.1f}s "
            f"→ {stage2_path} ({_format_size(stage2_path)})"
        )

    if args.install:
        from paths import _path
        for stage_tag, src_path, fname in (
            ("stage1", stage1_path, "hearth_tabnet.pth"),
            ("stage2", stage2_path, "hearth_risk_tabnet.pth"),
        ):
            if args.stage in ("both", stage_tag) and os.path.exists(src_path):
                dst_path = _path(fname)
                if os.path.abspath(src_path) != os.path.abspath(dst_path):
                    shutil.copy2(src_path, dst_path)
                    print(f"  [INSTALLED] {fname} → {dst_path}")

    elapsed = time.time() - t_start
    print("\n" + "=" * 64)
    print(f"  ALL REQUESTED STAGES COMPLETE  ({elapsed:.1f}s total)")
    if args.stage in ("both", "stage1"):
        print(f"    Stage-1 checkpoint: {stage1_path} ({_format_size(stage1_path)})")
    if args.stage in ("both", "stage2"):
        print(f"    Stage-2 checkpoint: {stage2_path} ({_format_size(stage2_path)})")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

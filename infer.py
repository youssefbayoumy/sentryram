#!/usr/bin/env python3
"""
infer.py — SentryRAM v4.0 Inference Demo
==========================================
Demonstrates how to use the trained model for GPU-accelerated prediction
on new network flow data.

Usage
-----
  # Predict from a CSV file (CICIDS2017 format, no Label column required)
  python infer.py --csv path/to/flows.csv

  # Predict from a single JSON feature dict
  python infer.py --json '{"Destination Port": 80, "Flow Duration": 100, ...}'

  # Run a quick self-test using a few rows from the archive/
  python infer.py --demo
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_pipeline.device import get_device
from ml_pipeline.inference import NetworkIntrusionPredictor


BANNER = """
┌──────────────────────────────────────────────────────────┐
│   SentryRAM v4.0 · GPU Inference Demo                    │
│   CICIDS2017 Network Intrusion Detection                  │
└──────────────────────────────────────────────────────────┘
"""


def _print_result(result: dict, idx: int = 0):
    tag    = "🚨 ATTACK" if result["is_attack"] else "✅ BENIGN"
    unc    = " ⚠️  (uncertain)" if result["uncertain"] else ""
    print(
        f"  [{idx:>4}]  {tag}  │  {result['label']:<35s}  "
        f"│  conf={result['confidence']:.4f}{unc}"
    )


def run_demo():
    """Run inference on a sample of rows from the archive/ folder."""
    import glob
    import pandas as pd
    import numpy as np
    from ml_pipeline import config

    csv_files = sorted(glob.glob(os.path.join(config.ARCHIVE_DIR, "*.csv")))
    if not csv_files:
        print("No CSV files found in archive/. Exiting.")
        sys.exit(1)

    device    = get_device()
    predictor = NetworkIntrusionPredictor(device=device)

    print(f"\n{'─'*70}")
    print("  Demo: classifying 5 random flows from each CSV file …")
    print(f"{'─'*70}")

    for csv_path in csv_files[:4]:  # first 4 files for brevity
        fname = os.path.basename(csv_path)
        df = pd.read_csv(csv_path, nrows=500)
        df.columns = df.columns.str.strip()
        label_col  = config.LABEL_COLUMN.strip()
        truth      = df[label_col].values if label_col in df.columns else None
        feat_cols  = [c for c in df.columns if c != label_col]
        X          = df[feat_cols].sample(min(5, len(df)), random_state=42).values

        labels, confs = predictor.predict_batch_numpy(X)
        print(f"\n  📁 {fname}")
        for i, (lbl, conf) in enumerate(zip(labels, confs)):
            is_attack = lbl != "BENIGN"
            uncertain = conf < 0.70
            tag       = "🚨 ATTACK" if is_attack else "✅ BENIGN"
            unc       = " ⚠️" if uncertain else ""
            print(f"      [{i}]  {tag}  {lbl:<35s}  conf={conf:.4f}{unc}")

    print(f"\n{'─'*70}\n")


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(description="SentryRAM v4.0 Inference")
    parser.add_argument("--csv",  type=str, help="Path to a CSV file of flow features")
    parser.add_argument("--json", type=str, help="JSON string of a single feature dict")
    parser.add_argument("--demo", action="store_true", help="Run demo on archive/ samples")
    args = parser.parse_args()

    if args.demo or (not args.csv and not args.json):
        run_demo()
        return

    device    = get_device()
    predictor = NetworkIntrusionPredictor(device=device)

    if args.json:
        features = json.loads(args.json)
        result   = predictor.predict(features)
        print("\n  Prediction:")
        _print_result(result)
        print()

    elif args.csv:
        import pandas as pd
        import numpy as np
        from ml_pipeline import config

        print(f"\n  Loading {args.csv} …")
        df = pd.read_csv(args.csv)
        df.columns = df.columns.str.strip()
        label_col  = config.LABEL_COLUMN.strip()
        feat_cols  = [c for c in df.columns if c != label_col]
        X          = df[feat_cols].values

        print(f"  Running inference on {len(X):,} rows …")
        labels, confs = predictor.predict_batch_numpy(X)

        attack_count  = int((labels != "BENIGN").sum())
        benign_count  = int((labels == "BENIGN").sum())
        print(f"\n  Results: {len(labels):,} flows → BENIGN={benign_count:,}  ATTACK={attack_count:,}\n")

        # Print first 20
        for i in range(min(20, len(labels))):
            result = {
                "label":      labels[i],
                "confidence": float(confs[i]),
                "is_attack":  labels[i] != "BENIGN",
                "uncertain":  confs[i] < 0.70,
            }
            _print_result(result, i)
        if len(labels) > 20:
            print(f"  … and {len(labels)-20} more rows (first 20 shown)")
        print()


if __name__ == "__main__":
    main()

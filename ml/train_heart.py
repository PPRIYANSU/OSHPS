"""Train the heart-disease model.  Usage (from Source_Code/):  python -m ml.train_heart"""
import argparse
from pathlib import Path

import sys

from ml.evaluation import train_and_save
from ml.preprocessing import (DATASET_INFO, DatasetUnavailableError, build_heart_pipeline, clean_heart, load_heart)
from ml.schema import HEART


def main(out_dir="models"):
    raw = load_heart()
    df = clean_heart(raw)
    print(f"Rows loaded: {len(raw)}; after cleaning: {len(df)}; positives: {df['HeartDisease'].mean():.1%}")
    bundle = train_and_save(df, HEART, build_heart_pipeline, "HeartDisease", out_dir,
                            DATASET_INFO["heart"])
    for name, r in bundle["metrics"].items():
        t = r["test"]
        print(f"{name:20s} CV AUC {r['cv_roc_auc_mean']:.3f} | test acc {t['accuracy']:.3f} "
              f"prec {t['precision']:.3f} rec {t['recall']:.3f} f1 {t['f1']:.3f} auc {t['roc_auc']:.3f}")
    print(f"Selected: {bundle['model_name']} -> {Path(out_dir) / 'heart_model.pkl'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="models")
    try:
        main(ap.parse_args().out_dir)
    except DatasetUnavailableError as exc:
        print(f"\nDATASET NOT AVAILABLE\n{exc}")
        sys.exit(1)

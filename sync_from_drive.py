"""Sync trained Colab outputs (from a downloaded ZIP) into this local project folder."""

import argparse
import os
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def sync_from_zip(zip_path):
    if not os.path.isfile(zip_path):
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BASE_DIR)
    print(f"Synced Colab outputs from '{zip_path}' into '{BASE_DIR}'")
    for item in ("models", "results", "model_config.json", "label_map.json"):
        p = os.path.join(BASE_DIR, item)
        print(f"  - {item}: {'OK' if os.path.exists(p) else 'MISSING'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Colab training outputs into local project folder.")
    parser.add_argument("--zip", required=True, help="Path to pad_ufes_20_v2_outputs.zip downloaded from Colab")
    args = parser.parse_args()
    sync_from_zip(args.zip)

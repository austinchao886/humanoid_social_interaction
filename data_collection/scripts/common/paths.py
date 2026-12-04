"""Locations of versioned data contracts within this package."""

from pathlib import Path

DATA_COLLECTION_ROOT = Path(__file__).resolve().parents[2]
DATASET_CONTRACT_PATH = DATA_COLLECTION_ROOT / "contracts/dataset/1.0.0/contract.json"

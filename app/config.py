from pathlib import Path

BASE_DIR=Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PREPROCESSED_DATA_DIR = DATA_DIR / "preprocessed"

MODEL_PATH = PREPROCESSED_DATA_DIR / "siamese_30k.pth"
INDEX_PATH = PREPROCESSED_DATA_DIR / "siamese_index.faiss"
METADATA_PATH = PREPROCESSED_DATA_DIR / "gallery_metadata.npz"
IMAGE_DIR = RAW_DATA_DIR / "images"

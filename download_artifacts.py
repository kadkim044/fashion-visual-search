from pathlib import Path    
from zipfile import ZipFile
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "data" / "preprocessed"
IMAGE_DIR = BASE_DIR / "data" / "raw" / "images"
MODEL_REPO = "HakimDZd/fashion-visual-search-artifacts"
GALLERY_REPO = "HakimDZd/fashion-visual-search-gallery"
MODEL_FILES = [
    "siamese_30k.pth",
    "siamese_index.faiss",
    "gallery_metadata.npz",
]

def download_model_artifacts():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILES:
        print(f"Downloading {filename}...")
        hf_hub_download(
            repo_id=MODEL_REPO,
            filename=filename,
            repo_type="model",
            local_dir=ARTIFACTS_DIR,
        )
        print(f"Downloaded {filename}")


def download_gallery():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    marker = IMAGE_DIR / ".gallery_download_complete"
    if marker.exists():
        print("Gallery already downloaded.")
        return
    print("Downloading gallery archive...")
    archive_path = hf_hub_download(
        repo_id=GALLERY_REPO,
        filename="gallery_images.zip",
        repo_type="dataset",
    )
    print("Extracting gallery images...")
    with ZipFile(archive_path, "r") as archive:
        archive.extractall(IMAGE_DIR)
    image_count = len(list(IMAGE_DIR.glob("*.jpg")))
    if image_count != 35542:
        raise RuntimeError(
            f"Expected 35542 images, found {image_count}"
        )
    marker.touch()
    print("Gallery images successfully extracted.")
def main():
    download_model_artifacts()
    download_gallery()
    print("\nProject setup completed!")
if __name__ == "__main__":
    main()
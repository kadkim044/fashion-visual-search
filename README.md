# Fashion Visual Search Engine

An end-to-end AI-powered fashion visual search engine built with PyTorch, ResNet50, Siamese Networks, FAISS, FastAPI, and Streamlit.

**[Live Demo](https://fashion-visual-search.streamlit.app/) · [GitHub Repository](https://github.com/kadkim044/fashion-visual-search)**

## Overview

This project implements an image-based fashion retrieval system that finds visually similar clothing and fashion products from an image query.

Users can upload a fashion item image through a Streamlit interface and retrieve similar products from a gallery of over 35,000 fashion images.

The system uses a fine-tuned Siamese Network built on a ResNet50 backbone to generate normalized 256-dimensional image embeddings. FAISS performs efficient similarity search over the embedding gallery, while FastAPI exposes the retrieval pipeline through a REST API.

The project demonstrates the development of a complete computer vision application, from model training and evaluation to backend integration and cloud deployment.

## Demo

**[Try the live application](https://fashion-visual-search.streamlit.app/)**

![Fashion Visual Search Demo](screenshots/DEMO.png)

The application allows users to:

- Upload a query image.
- Select the number of retrieved results.
- Visualize the most similar fashion products.
- Inspect similarity scores for retrieved images.

*The application is hosted on Streamlit Community Cloud's free tier. It may take some time to start after a period of inactivity.*

## Architecture

### Model and retrieval pipeline

```mermaid
flowchart TD
    A["User uploads an image"] --> B["Image preprocessing"]
    B --> C["Siamese Network"]
    C --> D["256D normalized embedding"]
    D --> E["FAISS similarity search"]
    E --> F["Top-K similar products"]
    F --> G["Display results"]
```

### Application architecture

The project supports two inference paths.

**Local architecture:**

```mermaid
flowchart TD
    A["Streamlit Frontend"] --> B["FastAPI Backend"]
    B --> C["Shared Inference Module"]
    C --> D["ResNet50 / Siamese Network"]
    C --> E["FAISS Index"]
    D --> F["Retrieved Products"]
    E --> F
    F --> B
    B --> A
```

**Cloud deployment architecture:**

```mermaid
flowchart TD
    A["Streamlit Community Cloud"] --> B["Streamlit Frontend"]
    B --> C["Shared Inference Module"]
    C --> D["Siamese Network"]
    C --> E["FAISS Index"]
    D --> F["Retrieved Products"]
    E --> F
    F --> B
```

The application follows a modular architecture separating the user interface, API layer, and retrieval pipeline.

1. **Frontend:** Streamlit provides the interface for uploading query images and displaying retrieval results.
2. **Backend:** FastAPI handles image uploads, validates input, and orchestrates the search pipeline in the local API architecture.
3. **Feature extraction:** The Siamese Network processes the query image and generates a normalized 256-dimensional embedding.
4. **Similarity search:** FAISS compares the query embedding against the precomputed gallery embeddings using inner product similarity.
5. **Results:** The retrieval pipeline returns the top-K most similar products, which are displayed by the frontend.

The model and FAISS index are loaded once using Streamlit's resource caching or when the FastAPI backend starts, avoiding repeated resource initialization.

Since the embeddings are L2-normalized, inner product similarity is equivalent to cosine similarity.

## Model

### Siamese Network

The retrieval model is a Siamese Network built around a shared ResNet50 backbone.

Its architecture consists of:

- **Backbone:** Pretrained ResNet50 for visual feature extraction.
- **Projection layer:** Replaces the original classification layer with a fully connected layer mapping 2048 features to 256 dimensions.
- **Normalization:** L2 normalization of the output embeddings.

Both branches share the same network weights and process two input images independently.

### Training

The model was trained using contrastive loss to learn an embedding space in which visually similar products are closer together and dissimilar products are farther apart.

Training configuration:

- Backbone: ResNet50 pretrained on ImageNet.
- Embedding dimension: 256.
- Loss function: Contrastive loss.
- Margin: 1.0.
- Trainable layers: ResNet50 layer4 and projection layer.
- Training subset: 30,000 images.
- Training duration: 5 epochs.

The model was trained using positive pairs (same product category) and negative pairs (different product categories).

### Checkpoint

The final model checkpoint is `siamese_30k.pth`.

The model generates normalized 256-dimensional embeddings used by the FAISS retrieval index.

## Dataset

The project uses the Fashion Product Images Small dataset from Kaggle.

Dataset characteristics:

- 44,419 usable images after cleaning.
- 142 product categories.
- Product metadata from `styles.csv`.

The dataset was divided into:

- Training gallery: 35,542 images.
- Validation queries: 8,877 images.

The validation split contains 120 categories. Categories with fewer than five images were retained entirely in the training split.

The training subset used for Siamese Network optimization contained 30,000 images.

## Evaluation

The Siamese Network was evaluated against a baseline ResNet50 feature extractor using the same gallery/query split.

Both approaches use FAISS for nearest-neighbor retrieval.

### Retrieval results

| Metric | Baseline ResNet50 | Siamese Network |
|---|---:|---:|
| Precision@10 | 0.7390 | 0.7740 |
| Recall@10 | 0.0163 | 0.0178 |
| mAP@10 | 0.6782 | 0.7225 |
| Precision@50 | 0.6782 | 0.7506 |
| Recall@50 | 0.0568 | 0.0711 |
| mAP@50 | 0.5923 | 0.6834 |

The Siamese Network improved retrieval performance across all reported metrics.

In particular:

- Precision@10 improved by 3.50 percentage points.
- mAP@10 improved by 4.42 percentage points.
- mAP@50 improved by 9.10 percentage points.

These results demonstrate the benefit of metric learning for fashion image retrieval compared with using the original pretrained ResNet50 features.

## Performance

Inference was benchmarked locally on CPU using 10 API requests.

| Component | Average time |
|---|---:|
| Image preprocessing | ~1.58 ms |
| Model inference | ~93.69 ms |
| FAISS search | ~3.31 ms |
| End-to-end API request | ~110.2 ms |

The component timings were measured separately, excluding the first two warm-up requests. End-to-end latency was measured independently.

Model inference is the main computational bottleneck, while FAISS similarity search takes only a small fraction of the total request time.

These measurements were obtained locally and may differ from cloud performance.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning and model inference |
| Torchvision | ResNet50 architecture and image preprocessing |
| NumPy | Numerical operations and embeddings |
| FAISS | Vector similarity search |
| FastAPI | REST API backend |
| Streamlit | User interface and cloud deployment |
| Pillow | Image loading and processing |
| Pandas | Dataset exploration and metadata |
| Matplotlib | Data visualization |
| Hugging Face Hub | Model and gallery artifact hosting |
| Pytest | Automated testing |
| Git / GitHub | Version control |

## Installation

### Requirements

- Python 3.13
- Git

The dataset and trained model artifacts are not included in this repository. They are downloaded automatically from Hugging Face.

### 1. Clone the repository

```bash
git clone https://github.com/kadkim044/fashion-visual-search.git
cd fashion-visual-search
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

For local development, including FastAPI, testing, and notebook dependencies:

```bash
pip install -r requirements-dev.txt
```

### 4. Download the model and gallery

Download the trained Siamese Network, FAISS index, gallery metadata, and required gallery images:

```bash
python download_artifacts.py
```

This automatically retrieves the required files from Hugging Face and places them in the expected directories.

The downloaded artifacts include:

- `siamese_30k.pth`
- `siamese_index.faiss`
- `gallery_metadata.npz`
- Gallery images

The original dataset files used for exploration and training are not automatically downloaded.

## Usage

The application consists of two services in the local development architecture: a FastAPI backend and a Streamlit frontend.

### 1. Start the API

From the project root:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start the frontend

Open a second terminal, activate the virtual environment, and run:

```bash
streamlit run frontend.py
```

The Streamlit interface will open in your browser.

### 3. Search for similar products

1. Upload a fashion image.
2. Select the number of results.
3. Click the search button.
4. Explore the retrieved products and their similarity scores.

## Deployment

The application is publicly deployed using **Streamlit Community Cloud**.

**[Open Fashion Visual Search](https://fashion-visual-search.streamlit.app/)**

The deployment:

- Uses the production dependencies defined in `requirements.txt`.
- Downloads the trained model and gallery artifacts from Hugging Face at startup.
- Uses Streamlit resource caching to avoid repeatedly loading the model and FAISS index.
- Performs inference directly through the shared Python inference module.
- Runs on CPU.

The cloud deployment uses direct inference rather than a separate FastAPI server. The FastAPI backend remains part of the project and can be run independently for local API usage and testing.

The first startup can take several minutes because the model, index, and gallery images must be downloaded and initialized. The free hosting tier may also put the application to sleep after inactivity.

## Testing

Automated tests are implemented using Pytest.

Run the complete test suite:

```bash
python -m pytest -v
```

The tests cover:

- API health checks.
- Valid image uploads and retrieval responses.
- Invalid image handling.
- Inference functionality.

## Project Structure

```text
fashion-visual-search/
├── app/
│   ├── __init__.py
│   ├── config.py
│   └── main.py
├── notebooks/
│   ├── 01-dataset-exploration.ipynb
│   ├── 02-image-preprocessing.ipynb
│   ├── 03-resnet-feature-extraction.ipynb
│   ├── 04-faiss-similarity-search.ipynb
│   └── 05-siamese-network.ipynb
├── src/
│   ├── __init__.py
│   └── inference.py
├── tests/
│   ├── test_api.py
│   └── test_inference.py
├── benchmark.py
├── download_artifacts.py
├── frontend.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

## Future Improvements

Potential improvements include:

- **Visual interface:** Improve product presentation with additional metadata and filtering.
- **Model optimization:** Explore more efficient backbones and inference optimization.
- **Retrieval quality:** Experiment with improved pair mining and metric learning strategies.
- **Scalability:** Investigate approximate nearest-neighbor indexing for larger product galleries.
- **Monitoring:** Add structured logging and API performance monitoring.

## Author

**GitHub:** [@kadkim044](https://github.com/kadkim044)
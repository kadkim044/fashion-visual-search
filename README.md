# Fashion Visual Search Engine

## Overview
An end-to-end AI-powered fashion visual search engine that retrieves visually similar clothing and fashion products from an image query.

Users can upload a fashion item image through a Streamlit interface and receive the most visually similar products from a gallery of over 44,000 fashion images.

The system uses a fine-tuned Siamese Network built on a ResNet50 backbone to generate 256-dimensional image embeddings. FAISS performs efficient similarity search over the embedding gallery, while FastAPI exposes the retrieval pipeline through a REST API.

The project demonstrates the development of a complete computer vision application, from model training and evaluation to backend integration and user-facing deployment.
## Demo

## Architecture
```mermaid
flowchart TD
    A["User uploads an image"] --> B["Streamlit Frontend"]
    B --> C["FastAPI Backend"]
    C --> D["Image Preprocessing"]
    D --> E["Siamese Network"]
    E --> F["256D Image Embedding"]
    F --> G["FAISS Similarity Search"]
    G --> H["Top-K Similar Products"]
    H --> C
    C --> B
    B --> I["Display Results"]
<WritingBlock id="63823" variant="standard">The application follows a modular architecture separating the user interface, API layer, and retrieval pipeline.
The application follows a modular architecture separating the user interface, API layer, and retrieval pipeline.

1. **Frontend:** Streamlit provides the interface for uploading query images and displaying retrieval results.
2. **Backend:** FastAPI handles image uploads, validates input, and orchestrates the search pipeline.
3. **Feature extraction:** The Siamese Network processes the query image and generates a normalized 256-dimensional embedding.
4. **Similarity search:** FAISS compares the query embedding against the precomputed gallery embeddings using inner product similarity.
5. **Results:** The API returns the top-K most similar products, which are displayed by the frontend.

The model and FAISS index are loaded once when the backend starts, avoiding repeated resource initialization for each request.
## Model

## Dataset

## Evaluation

## Performance

## Tech Stack

## Installation

## Usage

## Project Structure

## Future Improvements
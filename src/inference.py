import torch
import torch.nn as nn
import torchvision
from torchvision import models
import torch.nn.functional as F
import faiss
import numpy as np
from PIL import Image
from pathlib import Path
from app.config import MODEL_PATH, INDEX_PATH, METADATA_PATH
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
class SiameseNetwork(nn.Module):
    def __init__(self,embedding_dim=256):
        super().__init__()
        self.backbone=models.resnet50(weights=None)
        self.backbone.fc=nn.Linear(
            self.backbone.fc.in_features,
            embedding_dim
        )
    def forward_once(self,X):
        z=self.backbone(X)
        z=F.normalize(z,p=2,dim=1)
        return z
    def forward(self,img1,img2):
        z1=self.forward_once(img1)
        z2=self.forward_once(img2)
        return z1,z2
def load_model():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=SiameseNetwork(embedding_dim=256).to(device)
    checkpoint=torch.load(MODEL_PATH,map_location=device,weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model,device
def load_index():
    index=faiss.read_index(str(INDEX_PATH))
    return index
def load_metadata():
    metadata=np.load(METADATA_PATH)
    gallery_ids = metadata["ids"]
    gallery_categories = metadata["categories"]
    return gallery_ids,gallery_categories
def load_resources():
    model,device=load_model()
    index=load_index()
    gallery_ids,gallery_categories=load_metadata()
    return model,device,index,gallery_ids,gallery_categories
def get_transform():
    weights=models.ResNet50_Weights.DEFAULT
    transform=weights.transforms()
    return transform
def get_embedding(model,image,transform,device):
    start=time.perf_counter()
    img=transform(image)
    end=time.perf_counter()
    print(f"Preprocessing time: {(end-start)*1000:.2f} ms")
    img=img.unsqueeze(0).to(device)
    start=time.perf_counter()
    with torch.inference_mode():
        z=model.forward_once(img)
    end=time.perf_counter()
    print(f"Inference time: {(end-start)*1000:.2f} ms")
    return z.cpu().numpy()
def search_similar(index,embedding,gallery_ids,gallery_categories,k=10):
    start=time.perf_counter()
    D,I=index.search(embedding,k)
    end=time.perf_counter()
    print(f"FAISS search time: {(end-start)*1000:.2f} ms")
    return D,gallery_ids[I],gallery_categories[I]
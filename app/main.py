from fastapi import FastAPI,UploadFile,File,Query,HTTPException
from PIL import Image,UnidentifiedImageError
from src.inference import (
    load_resources,
    get_transform,
    get_embedding,
    search_similar,
)
app=FastAPI()
model,device,index,gallery_ids,gallery_categories=load_resources()
transform=get_transform()
@app.get("/")
def health_check():
    return {"status":200}
@app.post("/search")
def search(file:UploadFile=File(...),k:int=Query(default=10,ge=1,le=50)):
    try:
        img=Image.open(file.file).convert("RGB")
    except (UnidentifiedImageError,OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )
    embedding=get_embedding(model,img,transform,device)
    D,ids,categories=search_similar(index,embedding,gallery_ids,gallery_categories,k=k)
    return {
        "ids":ids.tolist(),
        "categories":categories.tolist(),
        "scores":D[0].tolist()
    }
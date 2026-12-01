from src.inference import *
from PIL import Image
import matplotlib.pyplot as plt
model,device,index,gallery_ids,gallery_categories=load_resources()
transform=get_transform()
img=Image.open("./data/raw/images/1163.jpg").convert("RGB")
embedding=get_embedding(model,img,transform,device)
D,ids,categories=search_similar(index,embedding,gallery_ids,gallery_categories,k=10)
fig,axes=plt.subplots(nrows=2,ncols=5,figsize=(12,5))
for id,axe in zip(ids[0],axes.flat):
    img_path=f"./data/raw/images/{id}.jpg"
    img=Image.open(img_path).convert("RGB")
    axe.imshow(img)
    axe.set_title(id)
plt.show()